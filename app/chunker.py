"""Small-to-big chunking.

Parent = one wiki section, size capped. This is the unit handed to the LLM.
Child  = ~250 word window inside a parent, with overlap. This is the unit that
         is embedded and scored.

See docs/DESIGN.md section 3.
"""

import re

from app.config import CHILD_OVERLAP_WORDS, CHILD_WORDS, PARENT_MAX_WORDS
from app.models import Child, Entry, Parent

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _word_count(text: str) -> int:
    return len(text.split())


def _sentence_ends(text: str) -> list[int]:
    """Word offsets just after each sentence boundary."""
    ends: list[int] = []
    offset = 0
    for sentence in _SENTENCE_SPLIT.split(text):
        offset += _word_count(sentence)
        ends.append(offset)
    return ends


def split_into_windows(
    text: str, size: int = CHILD_WORDS, overlap: int = CHILD_OVERLAP_WORDS
) -> list[tuple[int, int]]:
    """Return (start_word, end_word) windows, aligned to sentence boundaries."""
    words = text.split()
    total = len(words)
    if total == 0:
        return []
    if total <= size:
        return [(0, total)]

    ends = _sentence_ends(text)
    windows: list[tuple[int, int]] = []
    start = 0

    while start < total:
        end = min(start + size, total)
        if end < total:
            # Snap the cut to a sentence boundary when one is reasonably close,
            # so a chunk does not end mid-sentence.
            candidates = [e for e in ends if start + size // 2 < e <= end]
            if candidates:
                end = max(candidates)
        windows.append((start, end))
        if end >= total:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return windows


def build_header(scp_id: str, title: str, object_class: str, section: str) -> str:
    """The header prepended to every embedded chunk and every prompt block."""
    name = f"{scp_id} - {title}" if title else scp_id
    parts = [name]
    if object_class:
        parts.append(f"Object Class: {object_class}")
    parts.append(section)
    return " | ".join(parts)


def entry_to_parents(entry: Entry, max_words: int = PARENT_MAX_WORDS) -> list[Parent]:
    """Split an entry into size-capped parents, one per wiki section."""
    parents: list[Parent] = []
    seen: dict[str, int] = {}
    for section in entry.sections:
        words = section.text.split()
        if not words:
            continue

        if len(words) <= max_words:
            pieces = [(section.name, section.text.strip())]
        else:
            pieces = []
            for index, start in enumerate(range(0, len(words), max_words)):
                piece_words = words[start : start + max_words]
                pieces.append(
                    (f"{section.name} (part {index + 1})", " ".join(piece_words))
                )

        for name, text in pieces:
            text = text.strip()
            if not text:
                continue
            # Some entries repeat a section label (a second "Description", a
            # second "Addendum"), so parent ids have to stay unique.
            occurrence = seen.get(name, 0) + 1
            seen[name] = occurrence
            parent_id = f"{entry.scp_id}::{name}"
            if occurrence > 1:
                parent_id = f"{parent_id} #{occurrence}"
            parents.append(
                Parent(
                    parent_id=parent_id,
                    scp_id=entry.scp_id,
                    title=entry.title,
                    object_class=entry.object_class,
                    section=name,
                    text=text,
                    header=build_header(
                        entry.scp_id, entry.title, entry.object_class, name
                    ),
                    word_count=_word_count(text),
                )
            )
    return parents


def parents_to_children(
    parents: list[Parent],
    size: int = CHILD_WORDS,
    overlap: int = CHILD_OVERLAP_WORDS,
) -> list[Child]:
    """Cut every parent into overlapping child chunks."""
    children: list[Child] = []
    for parent in parents:
        for start, end in split_into_windows(parent.text, size=size, overlap=overlap):
            body = " ".join(parent.text.split()[start:end]).strip()
            if not body:
                continue
            children.append(
                Child(
                    chunk_id=f"{parent.parent_id}#{start}",
                    parent_id=parent.parent_id,
                    scp_id=parent.scp_id,
                    header=parent.header,
                    body=body,
                    start_word=start,
                )
            )
    return children
