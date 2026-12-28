import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import CHAT_MODEL, EVAL_DIR, JUDGE_MODEL, JUDGE_PROVIDER
from app.document_loader import load_entries
from app.ragas_eval import (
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
from scripts.run_eval import load_questions

SAMPLES_PATH = EVAL_DIR / "ragas_samples.json"
REPORT_PATH = EVAL_DIR / "ragas_report.json"


def select_questions(questions: list[dict], per_type: int | None) -> list[dict]:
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
    for sample in samples:
        for context in sample.contexts:
            if context and not context.startswith("["):
                return True
    return False


def refresh_contexts(chain, samples: list) -> list:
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
            save_samples(collected, SAMPLES_PATH)

        generated = build_samples(chain, todo, on_sample=checkpoint)
        save_samples(generated, SAMPLES_PATH)
        print(f"generated {len(generated)} answers in {time.time() - started:.0f}s")

    refresh_contexts(chain, samples)
    refresh_references(samples, questions)

    merged = {sample.question: sample for sample in samples + generated}
    ordered = [merged[question["q"]] for question in questions]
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
    from ragas import evaluate
    from ragas.run_config import RunConfig

    llm = build_the_judge(judge)
    embeddings = build_the_embeddings(judge)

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
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def summarise(scores: list[dict], samples: list) -> dict:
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
            print(
                f"warning: only {len(cached)} of {len(questions)} questions have "
                "cached answers - scoring those"
            )
        samples = refresh_references(cached, questions)
        if _needs_context_refresh(samples):
            refresh_contexts(load_chain(), samples)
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
        "judge_model": (
            JUDGE_MODEL if args.judge == "gemini" else CHAT_MODEL
        ),
        "summary": summarise(scores, samples),
        "questions": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=1), encoding="utf-8")
    temporary.replace(out_path)
    print(json.dumps(report["summary"], indent=1))
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
