import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import JUDGE_PROVIDER
from app.ragas_eval import (
    CONTEXT_FREE_METRICS,
    JUDGE_TIMEOUT,
    REFERENCE_METRICS,
    build_metrics,
    build_the_embeddings,
    build_the_judge,
)

from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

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
