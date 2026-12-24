"""SCP Foundation RAG - command line entry point.

    python main.py --build            # scrape, parse, chunk and embed the index
    python main.py --chat             # interactive chat (streams the answer)
    python main.py --ask "What is SCP-002?"
    python main.py --eval             # run the labelled eval set
    python main.py --retrieve-only "question"   # just show what retrieval returns
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# SCP titles carry emoji and typographic characters; the Windows console
# defaults to a code page that cannot encode them.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # pragma: no cover - non-tty streams
            pass

from app.config import INDEX_DIR  # noqa: E402
from app.embeddings import build_embeddings  # noqa: E402
from app.rag_chain import RagChain  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


def load_chain() -> RagChain:
    if not VectorStore.exists(INDEX_DIR):
        raise SystemExit(
            "No index found. Build it first:\n"
            "  python scripts/build_index.py\n"
            f"(expected in {INDEX_DIR})"
        )
    store = VectorStore.load(INDEX_DIR)
    print(
        f"loaded index: {store.meta.get('chunks', len(store.chunks))} chunks, "
        f"{store.meta.get('scp_entries', '?')} entries"
    )
    return RagChain(HybridRetriever(store, build_embeddings()))


def cmd_build() -> None:
    import scripts.build_index as build_index

    build_index.main([])


def cmd_chat(chain: RagChain) -> None:
    print("\nRAG is ready. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        started = time.time()
        print("🤖 ", end="", flush=True)
        thinking = False
        sources: list[str] = []
        for kind, text in chain.stream(question):
            if kind == "thinking":
                if not thinking:
                    print("(thinking... ", end="", flush=True)
                    thinking = True
                continue
            if kind == "sources":
                sources = list(text)
                continue
            if thinking:
                print(")", end="", flush=True)
                thinking = False
            print(text, end="", flush=True)
        if thinking:
            print(")", end="", flush=True)
        print(f"\n\n   [{time.time() - started:.0f}s]")
        if sources:
            print("   Sources:")
            for header in sources:
                print(f"     - {header}")
        print()


def cmd_ask(chain: RagChain, question: str) -> None:
    started = time.time()
    print("🤖 ", end="", flush=True)
    sources: list[str] = []
    for kind, text in chain.stream(question):
        if kind == "thinking":
            continue
        if kind == "sources":
            sources = list(text)
            continue
        print(text, end="", flush=True)
    print()
    if sources:
        print("\nSources:")
        for header in sources:
            print(f"  - {header}")
    print(f"   [{time.time() - started:.0f}s]")


def cmd_retrieve_only(chain: RagChain, question: str) -> None:
    parents, diagnostics = chain.retriever.retrieve(question)
    print(json.dumps(diagnostics, indent=1))
    for item in parents:
        print(f"\n--- {item.header}  (score {item.score:.5f}, {item.sources})")
        print(item.text[:400])


def cmd_eval(chain: RagChain, generate: bool = False, limit: int | None = None) -> None:
    from scripts.run_eval import load_questions, run_eval

    questions = load_questions()
    if limit:
        questions = questions[:limit]
    report = run_eval(chain, questions, generate=generate, limit=limit)
    print(json.dumps(report["metrics"], indent=1))
    for item in report["questions"]:
        mark = "OK  " if item["hit"] else ("MISS" if item.get("scored", True) else "--  ")
        print(
            f"  {mark} [{item['type']:<13}] {item['q'][:60]:<60} "
            f"-> {', '.join(item['retrieved'][:3]) or 'nothing'}"
        )
    if "answer_metrics" in report:
        print(json.dumps(report["answer_metrics"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="SCP Foundation RAG")
    parser.add_argument("--build", action="store_true", help="build the index")
    parser.add_argument("--chat", action="store_true", help="interactive chat")
    parser.add_argument("--ask", metavar="QUESTION", help="ask a single question")
    parser.add_argument("--eval", action="store_true", help="run the eval set")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="with --eval, also generate answers (slow)",
    )
    parser.add_argument(
        "--retrieve-only",
        metavar="QUESTION",
        help="show retrieval results without generating",
    )
    args = parser.parse_args()

    if args.build:
        cmd_build()
        return

    if not any([args.chat, args.ask, args.eval, args.retrieve_only]):
        parser.print_help()
        return

    chain = load_chain()
    if args.chat:
        cmd_chat(chain)
    if args.ask:
        cmd_ask(chain, args.ask)
    if args.retrieve_only:
        cmd_retrieve_only(chain, args.retrieve_only)
    if args.eval:
        cmd_eval(chain, generate=args.generate)


if __name__ == "__main__":
    main()
