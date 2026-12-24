"""Evaluate retrieval against the labelled question set.

    python scripts/run_eval.py              # retrieval metrics only (fast)
    python scripts/run_eval.py --generate   # also generate answers (slow: ~4 min each)
    python scripts/run_eval.py --limit 10

Retrieval metrics are the interesting ones: they isolate retrieval quality from
generation quality. Generation is ~4 minutes per question on this CPU, so
answer scoring is opt-in.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import EVAL_QUESTIONS_PATH  # noqa: E402
from app.document_loader import read_manifest  # noqa: E402


def load_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"no eval questions at {path}")
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def section_matches(section: str, expected: list[str]) -> bool:
    section_lower = section.lower()
    for want in expected:
        want = want.lower()
        if want in section_lower or section_lower in want:
            return True
    return False


def evaluate_retrieval(chain, questions: list[dict]) -> dict:
    manifest = {entry["scp_id"]: entry for entry in read_manifest()["entries"]}

    hits = 0
    reciprocal_rank = 0.0
    scored = 0
    per_question = []
    per_type_hits: dict[str, list[int]] = {}

    for question in questions:
        expected = question.get("expect_scp")
        expected_set = {expected} if expected else set()
        expected_set |= set(question.get("also_expect") or [])
        parents, diagnostics = chain.retriever.retrieve(question["q"])

        scp_ids = [item.parent.scp_id for item in parents]
        rank = next(
            (
                index + 1
                for index, scp_id in enumerate(scp_ids)
                if scp_id in expected_set
            ),
            0,
        )
        hit = rank > 0

        # Questions with no expected entry (out of corpus, out of series) are
        # not retrieval questions - they test abstention, and are scored in
        # the answer pass instead.
        is_retrieval_question = bool(expected_set)
        if is_retrieval_question:
            scored += 1
            hits += int(hit)
            reciprocal_rank += (1.0 / rank) if rank else 0.0
            kind = question.get("type", "?")
            bucket = per_type_hits.setdefault(kind, [0, 0])
            bucket[0] += int(hit)
            bucket[1] += 1

        section_hit = None
        expected_sections = question.get("expect_sections")
        if expected_sections and is_retrieval_question:
            # The section name lives in the parent section, but the object class
            # lives in the chunk header - so both are searched.
            section_hit = any(
                item.parent.scp_id in expected_set
                and (
                    section_matches(item.parent.section, expected_sections)
                    or section_matches(item.parent.header, expected_sections)
                )
                for item in parents
            )

        per_question.append(
            {
                "q": question["q"],
                "type": question.get("type", "?"),
                "expected": expected,
                "retrieved": scp_ids,
                "hit": hit,
                "rank": rank,
                "scored": is_retrieval_question,
                "section_hit": section_hit,
                "path": diagnostics.get("path"),
                "sections": [item.parent.section for item in parents],
                "manifest_class": manifest.get(expected, {}).get("object_class"),
            }
        )

    total = len(questions)
    metrics = {
        "questions": total,
        "scored": scored,
        "recall_at_parents": round(hits / scored, 3) if scored else 0.0,
        "mrr": round(reciprocal_rank / scored, 3) if scored else 0.0,
    }
    section_scored = [
        item for item in per_question if item.get("section_hit") is not None
    ]
    if section_scored:
        metrics["section_recall"] = round(
            sum(int(item["section_hit"]) for item in section_scored)
            / len(section_scored),
            3,
        )
    if per_type_hits:
        metrics["recall_by_type"] = {
            kind: round(hits / total, 3)
            for kind, (hits, total) in sorted(per_type_hits.items())
        }
    return {"metrics": metrics, "questions": per_question}


ABSTENTION_MARKERS = (
    "i don't know",
    "i do not know",
    "no information",
    "not in the archive",
    "does not contain",
    "no record",
    "not part of series 1",
    "outside of series 1",
    "outside series 1",
    "not covered",
    "cannot answer",
    "can't answer",
    "unable to answer",
)


def is_abstention(text: str) -> bool:
    """Did the model decline instead of making something up?"""
    lowered = text.lower()
    return any(marker in lowered for marker in ABSTENTION_MARKERS)


def evaluate_answers(chain, questions: list[dict], limit: int | None = None) -> list[dict]:
    results = []
    subset = questions[:limit] if limit else questions
    for index, question in enumerate(subset, start=1):
        started = time.time()
        answer = chain.answer(question["q"])
        text = answer.text.lower()
        expected = (question.get("expect_keywords") or [])
        keyword_hit = all(word.lower() in text for word in expected) if expected else None
        abstained = is_abstention(text)
        results.append(
            {
                "q": question["q"],
                "answer": answer.text,
                "keywords": expected,
                "keyword_hit": keyword_hit,
                "abstained": abstained,
                "expected_abstention": question.get("type")
                in {"out_of_corpus", "out_of_series"},
                "seconds": round(time.time() - started, 1),
                "sources": [item.header for item in answer.sources],
            }
        )
        print(f"[{index}/{len(subset)}] {question['q']} ({results[-1]['seconds']}s)")
    return results


def run_eval(chain, questions: list[dict], generate: bool = False, limit: int | None = None) -> dict:
    """Evaluate retrieval (and optionally answers) and return the report."""
    report = evaluate_retrieval(chain, questions)
    if generate:
        report["answers"] = evaluate_answers(chain, questions, limit)
        answered = report["answers"]
        keyword_scored = [item for item in answered if item["keyword_hit"] is not None]
        if keyword_scored:
            report["answer_metrics"] = {
                "keyword_accuracy": round(
                    sum(int(item["keyword_hit"]) for item in keyword_scored)
                    / len(keyword_scored),
                    3,
                ),
            }
        should_abstain = [item for item in answered if item["expected_abstention"]]
        if should_abstain:
            report["answer_metrics"]["abstention_rate"] = round(
                sum(int(item["abstained"]) for item in should_abstain)
                / len(should_abstain),
                3,
            )
            report["answer_metrics"]["abstention_expected"] = len(should_abstain)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    parser.add_argument("--generate", action="store_true", help="also generate answers")
    parser.add_argument("--limit", type=int, default=None, help="first N questions")
    parser.add_argument("--out", default=None, help="write the report as JSON")
    args = parser.parse_args()

    from main import load_chain  # imported late so --help works without an index

    chain = load_chain()
    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]

    report = run_eval(chain, questions, generate=args.generate, limit=args.limit)
    print(json.dumps(report["metrics"], indent=1))
    for item in report["questions"]:
        mark = "OK  " if item["hit"] else ("MISS" if item.get("scored", True) else "--  ")
        print(
            f"  {mark} [{item['type']:<13}] {item['q'][:60]:<60} "
            f"-> {', '.join(item['retrieved'][:3]) or 'nothing'}"
        )
    if "answer_metrics" in report:
        print(json.dumps(report["answer_metrics"], indent=1))

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
