import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import config
from app.document_loader import (
    build_chunks,
    load_entries,
    write_entry,
    write_manifest,
)
from app.embeddings import build_embeddings
from app.parser import parse_entry, parse_index
from app.scraper import fetch_index_html, scrape_all
from app.vector_store import VectorStore


def collect_scp_ids(limit: int | None = None) -> list[str]:
    index_html = fetch_index_html()
    titles = parse_index(index_html)
    ids = sorted(titles)
    if limit:
        ids = ids[:limit]
    return ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the SCP RAG index")
    parser.add_argument("--limit", type=int, default=None, help="only N entries")
    parser.add_argument(
        "--ids",
        default=None,
        help="comma separated entry numbers to build (e.g. 002,173,096)",
    )
    parser.add_argument("--scrape-only", action="store_true")
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--no-scrape", action="store_true", help="use the raw cache")
    parser.add_argument(
        "--batch-size", type=int, default=16, help="chunks embedded per request"
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="where to write the index (default: data/index)",
    )
    parser.add_argument(
        "--no-parse",
        action="store_true",
        help="skip parsing and use the .txt files already on disk",
    )
    args = parser.parse_args(argv)

    index_dir = Path(args.index_dir) if args.index_dir else config.INDEX_DIR

    if args.ids:
        wanted = [part.strip().zfill(3) for part in args.ids.split(",") if part.strip()]
        scp_ids = [scp_id for scp_id in collect_scp_ids() if scp_id in wanted]
    else:
        scp_ids = collect_scp_ids(args.limit)
    print(f"index lists {len(scp_ids)} entries")

    if not args.no_scrape:
        started = time.time()
        scrape_all(scp_ids)
        print(f"scrape finished in {time.time() - started:.0f}s")

    if args.scrape_only:
        return

    if not args.no_parse:
        index_html = fetch_index_html()
        titles = parse_index(index_html)
        entries = []
        for scp_id in scp_ids:
            raw_path = config.RAW_DIR / f"scp-{scp_id}.html"
            if not raw_path.exists():
                continue
            page_html = raw_path.read_text(encoding="utf-8", errors="ignore")
            entry = parse_entry(
                page_html,
                scp_id=f"SCP-{scp_id}",
                title=titles.get(scp_id, ""),
                url=f"https://scp-wiki.wikidot.com/scp-{scp_id}",
            )
            entries.append(entry)
            write_entry(entry, config.TXT_DIR / f"scp-{scp_id}.txt")

        total_words = sum(entry.word_count for entry in entries)
        with_sections = sum(1 for entry in entries if entry.sections)
        print(
            f"parsed {len(entries)} entries "
            f"({with_sections} with sections, {total_words / 1000:.0f}k words) "
            f"-> {config.TXT_DIR}"
        )

    if args.parse_only:
        return

    disk_entries = [
        entry
        for entry in load_entries()
        if entry.scp_id.split("-")[-1] in set(scp_ids)
    ]
    write_manifest(load_entries())
    parents, children = build_chunks(disk_entries)
    print(f"{len(parents)} parents, {len(children)} child chunks")

    embeddings = build_embeddings()
    VectorStore.build(
        children,
        parents,
        embeddings,
        index_dir=index_dir,
        batch_size=args.batch_size,
    )
    print(f"index written to {index_dir}")


if __name__ == "__main__":
    main()
