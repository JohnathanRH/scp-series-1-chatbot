"""Smoke test: does RAGAS actually work against the judge?

    python scripts/spike_ragas.py                  # the Gemini judge
    python scripts/spike_ragas.py --judge local    # the local model

The first version of this script called ``metric.score(...)`` with every
keyword argument at once. That fails, because each RAGAS metric takes a
different set of inputs:

    faithfulness       user_input, response, retrieved_contexts
    answer_relevancy   user_input, response
    context_precision  user_input, retrieved_contexts, reference
    context_recall     user_input, retrieved_contexts, reference
    semantic_similarity reference, response

The supported path is ``evaluate()``, which builds the right call per metric
from the dataset columns. This script now uses that path, on two hand-written
samples, so it is fast enough to run as a check before the real eval.

It prints the score of every metric and how long it took, which is what the
cost model for the full run is built on.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import JUDGE_PROVIDER  # noqa: E402
from app.ragas_eval import (  # noqa: E402
    CONTEXT_FREE_METRICS,
    JUDGE_TIMEOUT,
    REFERENCE_METRICS,
    build_metrics,
    build_the_embeddings,
    build_the_judge,
)

from ragas import evaluate  # noqa: E402
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample  # noqa: E402

SAMPLES = [
    SingleTurnSample(
        user_input="What is the object class of SCP-002?",
        response='The object class of SCP-002 is Euclid [SCP-002 - The "Living" Room | Object Class: Euclid]',
        retrieved_contexts=[
            'SCP-002 - The "Living" Room | Object Class: Euclid',
            "SCP-002 resembles a tumorous, fleshy growth with a volume of roughly 60 m3.",
        ],
        reference="The object class of SCP-002 is Euclid.",
    ),
    SingleTurnSample(
        user_input="How is SCP-173 contained?",
        response="SCP-173 is kept in a locked container, and no fewer than three personnel may enter at once.",
        retrieved_contexts=[
            "SCP-173 - The Sculpture | Special Containment Procedures",
            "SCP-173 is to be kept in a locked container at all times. "
            "No fewer than three personnel may enter the container simultaneously.",
        ],
        reference="SCP-173 is kept in a locked container at all times.",
    ),
]


def main() -> None:
    import argparse

    from ragas.run_config import RunConfig

    parser = argparse.ArgumentParser(description="Smoke test the RAGAS judge")
    parser.add_argument("--judge", choices=("gemini", "local"), default=JUDGE_PROVIDER)
    args = parser.parse_args()

    llm = build_the_judge(args.judge)
    embeddings = build_the_embeddings(args.judge)
    dataset = EvaluationDataset(samples=SAMPLES)

    # A judge call takes 250-900 seconds on the *local* model, and RAGAS's
    # default timeout of 180 seconds would time every call out and retry it
    # ten times. The Gemini judge answers in seconds, but the generous
    # timeout costs nothing and keeps both judges working.
    run_config = RunConfig(timeout=JUDGE_TIMEOUT, max_retries=2, max_workers=4)

    for names in (CONTEXT_FREE_METRICS, REFERENCE_METRICS):
        started = time.time()
        result = evaluate(
            dataset,
            metrics=build_metrics(llm, embeddings, names),
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True,
        )
        elapsed = time.time() - started
        print(f"\n--- {', '.join(names)} ({elapsed:.0f}s) ---", flush=True)
        for row in result.scores:
            print("  " + str(row), flush=True)

if __name__ == "__main__":
    main()
