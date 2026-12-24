"""Scrape the SCP wiki into a local cache of raw HTML.

Politeness rules (docs/DESIGN.md 2.2):
  * one request per second, sequential
  * a descriptive User-Agent
  * exponential backoff, honouring Retry-After
  * every page is cached on disk, so re-runs are free and resumable
"""

import random
import time
from pathlib import Path

import requests

from app.config import (
    RAW_DIR,
    SCRAPE_DELAY,
    SCRAPE_RETRIES,
    SCRAPE_TIMEOUT,
    USER_AGENT,
    WIKI_BASE_URL,
    WIKI_INDEX_URL,
)


class ScraperError(RuntimeError):
    pass


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def _get(session: requests.Session, url: str) -> str:
    last_error: Exception | None = None
    for attempt in range(SCRAPE_RETRIES):
        try:
            response = session.get(url, timeout=SCRAPE_TIMEOUT)
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 30))
                print(f"  429 rate limited, waiting {wait}s")
                time.sleep(wait)
                continue
            if response.status_code >= 500:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.text
        except requests.RequestException as error:  # network hiccup / 5xx
            last_error = error
            time.sleep(2**attempt)
    raise ScraperError(f"failed to fetch {url}: {last_error}")


def fetch_index_html(cache_path: Path | None = None) -> str:
    """Fetch (and cache) the series index page."""
    cache_path = cache_path or (RAW_DIR / "index.html")
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="ignore")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"fetching index page {WIKI_INDEX_URL}")
    html = _get(_session(), WIKI_INDEX_URL)
    cache_path.write_text(html, encoding="utf-8")
    return html


def entry_url(scp_id: str) -> str:
    return f"{WIKI_BASE_URL}/scp-{scp_id}"


def raw_path(scp_id: str) -> Path:
    return RAW_DIR / f"scp-{scp_id}.html"


def fetch_entry(scp_id: str, session: requests.Session | None = None) -> Path:
    """Fetch one entry into the raw cache. Returns the cached file path."""
    path = raw_path(scp_id)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    session = session or _session()
    html = _get(session, entry_url(scp_id))
    path.write_text(html, encoding="utf-8")
    return path


def scrape_all(
    scp_ids: list[str],
    delay: float = SCRAPE_DELAY,
    stop_on_error: bool = False,
) -> dict[str, Path]:
    """Fetch every entry in `scp_ids`. Cached pages are not re-fetched."""
    session = _session()
    fetched: dict[str, Path] = {}
    failures: list[str] = []

    for index, scp_id in enumerate(scp_ids, start=1):
        path = raw_path(scp_id)
        cached = path.exists() and path.stat().st_size > 0
        try:
            fetch_entry(scp_id, session)
        except ScraperError as error:
            failures.append(scp_id)
            print(f"[{index}/{len(scp_ids)}] scp-{scp_id} FAILED: {error}")
            if stop_on_error:
                raise
            continue

        fetched[scp_id] = path
        state = "cached" if cached else "fetched"
        if not cached:
            time.sleep(delay + random.uniform(0, 0.4))
        if index % 25 == 0 or not cached:
            print(f"[{index}/{len(scp_ids)}] scp-{scp_id} {state} "
                  f"({len(fetched)} ok, {len(failures)} failed)")

    if failures:
        print(f"WARNING: {len(failures)} pages failed: {', '.join(failures[:20])}")
    return fetched
