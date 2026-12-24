"""Manual generation checks against a small index.

    INDEX_DIR=data/index_test python scripts/check_generation.py

Prints the answer and the retrieved sources for each question, so the
abstention behaviour and the citation format can be eyeballed.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import INDEX_DIR  # noqa: E402
from app.embeddings import build_embeddings  # noqa: E402
from app.rag_chain import RagChain  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402

QUESTIONS = [
    "What is the object class of SCP-002?",
    "Who won the 2022 FIFA World Cup?",
    "What is SCP-3008?",
    "How is SCP-173 contained?",
]


def main() -> None:
    store = VectorStore.load(INDEX_DIR)
    chain = RagChain(HybridRetriever(store, build_embeddings()))
    for question in QUESTIONS:
        started = time.time()
        print("=" * 70)
        print(f"Q: {question}")
        parents, diagnostics = chain.retriever.retrieve(question)
        print(f"   path={diagnostics.get('path')} parents={diagnostics.get('parents')}")
        answer_parts: list[str] = []
        for kind, text in chain.stream(question):
            if kind == "answer":
                answer_parts.append(text)
        print(f"A: {''.join(answer_parts)}")
        print(f"   ({time.time() - started:.0f}s)")
    print("=" * 70)


if __name__ == "__main__":
    main()
