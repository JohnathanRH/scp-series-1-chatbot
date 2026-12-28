import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import INDEX_DIR
from app.embeddings import build_embeddings
from app.rag_chain import RagChain
from app.retrieval import HybridRetriever
from app.vector_store import VectorStore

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
