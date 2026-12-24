"""Score the RAG pipeline with RAGAS.

    python scripts/run_ragas.py                 # full eval set
    python scripts/run_ragas.py --limit 10      # first N questions
    python scripts/run_ragas.py --build-only    # just collect the samples
    python scripts/run_ragas.py --reuse-samples # score the cached samples
    python scripts/run_ragas.py --out report.json

Two phases, because they cost very different amounts:

1. **Collect** - run the RAG over every question: retrieve the contexts and
   generate the answer. That is one generation per question, about 90-200
   seconds each on this CPU. The result is cached in
   ``data/eval/ragas_samples.json``, so it is paid for once.

2. **Score** - hand the samples to RAGAS, which asks the judge model to rate
   each one. This is several more LLM calls per question, and it is the
   slower phase.

The judge is Gemini by default (see ``JUDGE_MODEL`` / ``JUDGE_PROVIDER`` in
``app/config.py``). It must not be the model that wrote the answers: a model
grading its own output flatters itself. ``--judge local`` goes back to the
LM Studio model, which is only useful for measuring how much the
self-judging flattered it. Both are handled in ``app/ragas_eval.py``.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# OpenBLAS allocates a per-thread buffer, and on a small box (this one has
# 6 GB) several threads asking for one at once can fail the allocation
# outright - "Memory allocation still failed after 10 retries" and the run
# dies before it starts. One thread is plenty here: the scoring phase is
# waiting on the network, not on arithmetic. This has to be set before
# numpy is imported, which happens below.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import CHAT_MODEL, EVAL_DIR, JUDGE_MODEL, JUDGE_PROVIDER  # noqa: E402
from app.document_loader import load_entries  # noqa: E402
from app.ragas_eval import (  # noqa: E402
    CONTEXT_FREE_METRICS,
    JUDGE_TIMEOUT,
    REFERENCE_METRICS,
    build_metrics,
    build_reference,
    build_samples,
    build_the_embeddings,
    build_the_judge,
    load_samples,
    samples_for,
    save_samples,
)
from scripts.run_eval import load_questions  # noqa: E402

SAMPLES_PATH = EVAL_DIR / "ragas_samples.json"
REPORT_PATH = EVAL_DIR / "ragas_report.json"


def select_questions(questions: list[dict], per_type: int | None) -> list[dict]:
    """A stratified subset: the first ``per_type`` questions of each type.

    The full set is 53 questions and every one of them costs a generation.
    Taking the same number from each type keeps the subset representative -
    a plain "first N" would be dominated by the id_lookup questions.
    """
    if not per_type:
        return questions
    seen: dict[str, int] = {}
    chosen: list[dict] = []
    for question in questions:
        kind = question.get("type", "?")
        if seen.get(kind, 0) < per_type:
            seen[kind] = seen.get(kind, 0) + 1
            chosen.append(question)
    return chosen


def _needs_context_refresh(samples: list) -> bool:
    """Do the cached contexts need re-retrieving?

    They do if they were cached without their label - the prompt hands the
    model ``[header]\\ntext``, and judging the bare text instead is what
    makes the judge unable to tell an Addendum from a Description.

    Loading the index is expensive (a few hundred MB on a small box), so the
    scoring phase only does it when there is a reason to.
    """
    for sample in samples:
        for context in sample.contexts:
            if context and not context.startswith("["):
                return True
    return False


def refresh_contexts(chain, samples: list) -> list:
    """Re-retrieve, so the judge sees the labelled blocks the model saw.

    Retrieval costs no LLM call and is deterministic - the same query over
    the same index returns the same parents - so the cached answers can be
    kept and only the contexts rebuilt.

    This matters because the prompt hands the model ``[header]\\ntext`` and
    asks it to cite the label. Judging the bare text instead makes the
    judge unable to tell an Addendum from a Description, and it punishes the
    model for asserting which section it read - a claim the header supports
    and the bare text does not.
    """
    drifted = 0
    for sample in samples:
        parents, _ = chain.retriever.retrieve(sample.question, chain.top_parents)
        headers = [parent.header for parent in parents]
        if headers != sample.sources:
            drifted += 1
        sample.contexts = [f"[{parent.header}]\n{parent.text}" for parent in parents] or [
            ""
        ]
    if drifted:
        print(
            f"note: retrieval returned different blocks for {drifted} of "
            f"{len(samples)} questions than the cached run"
        )
    return samples


def refresh_references(samples: list, questions: list[dict]) -> list:
    """Recompute the reference answer of every sample.

    The reference is derived from the corpus, not from the model, so it can be
    rebuilt for free - and it has to be, because a cached reference goes
    stale the moment ``build_reference`` changes. Scoring against the stale
    one would quietly measure the wrong thing.
    """
    entries = {entry.scp_id: entry for entry in load_entries()}
    by_question = {question["q"]: question for question in questions}
    for sample in samples:
        question = by_question.get(sample.question)
        if question is None:
            continue
        scp_id = question.get("expect_scp") or sample.scp_id
        sample.reference = build_reference(question, entries.get(scp_id or ""))
    return samples


def collect(chain, questions: list[dict], generate_missing: bool = True) -> list:
    """Phase 1: retrieve + generate for every question.

    Answers that are already cached are always reused - by question, so the
    cache stays valid when the question set grows. ``generate_missing=False``
    means "score what is there and nothing else".

    The cached *reference* answers are recomputed rather than reused. The
    reference is derived from the corpus by ``build_reference``, not from the
    model, so it costs nothing to rebuild - and if the reference builder
    changes, the cache would otherwise keep serving the old references and
    quietly score the run against the wrong thing.
    """
    cached = load_samples(SAMPLES_PATH)
    by_question = {sample.question: sample for sample in cached}
    wanted = [question["q"] for question in questions]
    have = [q for q in wanted if q in by_question]

    entries = {entry.scp_id: entry for entry in load_entries()}

    samples: list = []
    todo: list[dict] = []
    for question in questions:
        if question["q"] in by_question:
            sample = by_question[question["q"]]
            sample.reference = build_reference(
                question, entries.get(question.get("expect_scp") or sample.scp_id or "")
            )
            samples.append(sample)
        else:
            todo.append(question)

    if have:
        print(f"reusing {len(have)} cached answers, generating {len(todo)}")
    elif todo:
        print(f"generating {len(todo)} answers")

    if todo and not generate_missing:
        raise SystemExit(
            f"{len(todo)} of {len(questions)} questions have no cached answer "
            "(drop --reuse-samples to generate them)"
        )

    if todo:
        started = time.time()

        def checkpoint(collected: list) -> None:
            # Saved after every question: an interrupted run keeps its progress.
            save_samples(collected, SAMPLES_PATH)

        generated = build_samples(chain, todo, on_sample=checkpoint)
        save_samples(generated, SAMPLES_PATH)
        print(f"generated {len(generated)} answers in {time.time() - started:.0f}s")

    # The cached answers are kept, but the contexts and references they are
    # scored against are rebuilt, so a change to either cannot go unnoticed.
    refresh_contexts(chain, samples)
    refresh_references(samples, questions)

    # Back into the order the questions were asked in.
    merged = {sample.question: sample for sample in samples + generated}
    ordered = [merged[question["q"]] for question in questions]
    # The refreshed contexts and references have to go back to disk, or the
    # next run would pick up the stale ones from the cache again.
    save_samples(ordered, SAMPLES_PATH)
    return ordered


def _dataset(samples: list):
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

    return EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=sample.question,
                response=sample.answer,
                retrieved_contexts=sample.contexts or [""],
                reference=sample.reference or "",
            )
            for sample in samples
        ]
    )


def score(samples: list, judge: str = JUDGE_PROVIDER) -> list[dict]:
    """Phase 2: let RAGAS rate the samples.

    Two passes, because the metrics need different inputs. The context-free
    metrics (faithfulness, answer relevancy) run over every sample; the
    reference metrics (context precision, context recall, semantic
    similarity) only run over the samples that have a reference answer - the
    abstention questions have none, and scoring them against an empty
    reference would be meaningless.
    """
    from ragas import evaluate
    from ragas.run_config import RunConfig

    llm = build_the_judge(judge)
    embeddings = build_the_embeddings(judge)

    # RAGAS's defaults are wrong for the local judge: a 180 second timeout and
    # 10 retries, while one judge call there takes 250-900 seconds. Without
    # this every call times out and is retried ten times over. The Gemini
    # judge answers in seconds, so the generous timeout costs nothing.
    #
    # max_workers is 4: the local judge was served by LM Studio with
    # `--parallel 4`, and more workers than slots just makes that server
    # thrash its KV cache. The Gemini judge is unaffected by that, but 4 is
    # also a comfortable rate against the free tier.
    run_config = RunConfig(timeout=JUDGE_TIMEOUT, max_retries=2, max_workers=4)

    scores: list[dict] = [{} for _ in samples]
    started = time.time()

    passes = [
        (CONTEXT_FREE_METRICS, list(range(len(samples)))),
        (REFERENCE_METRICS, [i for i, s in enumerate(samples) if s.reference]),
    ]

    for names, indexes in passes:
        if not indexes:
            continue
        subset = [samples[i] for i in indexes]
        print(f"scoring {names} over {len(subset)} samples", flush=True)
        result = evaluate(
            _dataset(subset),
            metrics=build_metrics(llm, embeddings, names),
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True,
        )
        for index, row in zip(indexes, result.scores):
            scores[index].update(
                {name: value for name, value in row.items() if name in names}
            )

    print(f"scored in {time.time() - started:.0f}s")
    return scores


def _usable(value) -> float | None:
    """A score worth averaging, or None.

    A metric that raised is recorded as NaN by RAGAS, and NaN would poison
    every average it touched.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def summarise(scores: list[dict], samples: list) -> dict:
    """Aggregate the scores, and split them by question type."""
    names = sorted({name for row in scores for name in row})
    totals: dict[str, list[float]] = {name: [] for name in names}
    by_type: dict[str, dict[str, list[float]]] = {}

    for row, sample in zip(scores, samples):
        kind = sample.type or "?"
        for name in names:
            value = _usable(row.get(name))
            if value is None:
                continue
            totals.setdefault(name, []).append(value)
            by_type.setdefault(kind, {}).setdefault(name, []).append(value)

    summary = {
        "overall": {
            name: round(sum(values) / len(values), 3)
            for name, values in totals.items()
            if values
        },
        "counts": {name: len(values) for name, values in totals.items()},
        "by_type": {
            kind: {
                name: round(sum(values) / len(values), 3)
                for name, values in per_metric.items()
                if values
            }
            for kind, per_metric in by_type.items()
        },
    }

    abstentions = [i for i, sample in enumerate(samples) if sample.abstained]
    answered = [i for i, sample in enumerate(samples) if not sample.abstained]
    summary["abstentions"] = len(abstentions)
    summary["answered"] = len(answered)
    if answered:
        # The abstention questions have no answer to be faithful to, so the
        # generation metrics are only meaningful on the answered ones.
        summary["generation_metrics_on_answered"] = {
            name: round(
                sum(scores[i][name] for i in answered if _usable(scores[i].get(name)) is not None)
                / max(1, sum(1 for i in answered if _usable(scores[i].get(name)) is not None)),
                3,
            )
            for name in names
            if any(_usable(scores[i].get(name)) is not None for i in answered)
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the RAG pipeline with RAGAS")
    parser.add_argument("--limit", type=int, default=None, help="first N questions")
    parser.add_argument(
        "--per-type",
        type=int,
        default=None,
        help="take N questions of each type instead of the whole set",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="collect the samples (retrieve + generate) and stop",
    )
    parser.add_argument(
        "--reuse-samples",
        action="store_true",
        help="score the cached samples without regenerating them",
    )
    parser.add_argument("--out", default=str(REPORT_PATH))
    parser.add_argument(
        "--judge",
        choices=("gemini", "local"),
        default=JUDGE_PROVIDER,
        help="who scores the answers (default: %(default)s)",
    )
    args = parser.parse_args()

    questions = load_questions()
    questions = select_questions(questions, args.per_type)
    if args.limit:
        questions = questions[: args.limit]
    print(f"{len(questions)} questions")

    from main import load_chain

    if args.reuse_samples:
        samples = load_samples(SAMPLES_PATH)
        if not samples:
            raise SystemExit(f"no cached samples at {SAMPLES_PATH}")
        cached = samples_for(samples, questions)
        if len(cached) < len(questions):
            # A partial cache is normal: the collection phase is the slow one
            # and it checkpoints every answer.
            print(
                f"warning: only {len(cached)} of {len(questions)} questions have "
                "cached answers - scoring those"
            )
        samples = refresh_references(cached, questions)
        # The contexts only need rebuilding if they were cached without their
        # label. The index is a big thing to load for nothing, and on a small
        # box it is the difference between running and not.
        if _needs_context_refresh(samples):
            refresh_contexts(load_chain(), samples)
        # Persist the refreshed contexts and references, so the next run does
        # not have to rebuild them and the cache never serves a stale one.
        save_samples(samples, SAMPLES_PATH)
    else:
        chain = load_chain()
        samples = collect(chain, questions, generate_missing=True)

    if args.build_only:
        print(f"samples written to {SAMPLES_PATH}")
        return

    scores = score(samples, args.judge)
    rows = []
    for sample, row in zip(samples, scores):
        record = {
            name: (_usable(value) if name in row else None)
            for name, value in row.items()
        }
        record.update(
            {
                "q": sample.question,
                "type": sample.type,
                "scp_id": sample.scp_id,
                "path": sample.path,
                "abstained": sample.abstained,
                "answer": sample.answer,
                "reference": sample.reference,
                "sources": sample.sources,
            }
        )
        rows.append(record)

    report = {
        "judge": args.judge,
        # Which model actually did the scoring, so a report says on its own
        # who judged it - "gemini" alone does not.
        "judge_model": (
            JUDGE_MODEL if args.judge == "gemini" else CHAT_MODEL
        ),
        "summary": summarise(scores, samples),
        "questions": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic, so a shutdown while writing leaves the previous report intact.
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=1), encoding="utf-8")
    temporary.replace(out_path)
    print(json.dumps(report["summary"], indent=1))
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
