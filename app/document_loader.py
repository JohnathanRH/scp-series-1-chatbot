"""Load parsed SCP entries from disk and turn them into chunks.

The on-disk format is one plain-text file per entry (data/scp/scp-NNN.txt):

    SCP-002: The "Living" Room
    Source: https://scp-wiki.wikidot.com/scp-002
    Object Class: Euclid

    ## Special Containment Procedures
    SCP-002 is to remain connected to a suitable power supply ...

Plain text keeps the corpus human-inspectable and diffable; this module is the
only thing that needs to understand the format.
"""

import json
import re
from pathlib import Path

from app.chunker import entry_to_parents, parents_to_children
from app.config import MANIFEST_PATH, TXT_DIR
from app.models import Child, Entry, Parent, Section

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def write_entry(entry: Entry, path: Path) -> None:
    """Write one entry to its .txt file."""
    lines = [
        f"{entry.scp_id}: {entry.title}" if entry.title else entry.scp_id,
        f"Source: {entry.url}",
    ]
    if entry.object_class:
        lines.append(f"Object Class: {entry.object_class}")
    lines.append("")

    for section in entry.sections:
        lines.append(f"## {section.name}")
        lines.append(section.text.strip())
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def read_entry(path: Path) -> Entry:
    """Read one entry .txt file back into an :class:`Entry`."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    head, _, body = raw.partition("\n\n")

    title = ""
    url = ""
    object_class = ""
    scp_id = path.stem.replace("scp-", "SCP-")
    for line in head.splitlines():
        if line.startswith("Source:"):
            url = line.split(":", 1)[1].strip()
        elif line.startswith("Object Class:"):
            object_class = line.split(":", 1)[1].strip()
        elif line.strip():
            first = line.split(":", 1)[0].strip()
            title = line.split(":", 1)[1].strip() if ":" in line else line.strip()
            scp_id = first

    matches = list(_SECTION_RE.finditer(body))
    sections: list[Section] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if text:
            sections.append(Section(name=match.group(1).strip(), text=text))

    return Entry(
        scp_id=scp_id,
        title=title,
        url=url,
        object_class=object_class,
        sections=sections,
    )


def load_entries(txt_dir: Path = TXT_DIR) -> list[Entry]:
    """Load every parsed entry from disk."""
    if not txt_dir.exists():
        return []
    entries = []
    for path in sorted(txt_dir.glob("scp-*.txt")):
        entries.append(read_entry(path))
    return entries


def build_chunks(
    entries: list[Entry],
    child_words: int | None = None,
    overlap: int | None = None,
) -> tuple[list[Parent], list[Child]]:
    """Turn entries into (parents, children)."""
    parents: list[Parent] = []
    for entry in entries:
        parents.extend(entry_to_parents(entry))

    if child_words is None and overlap is None:
        children = parents_to_children(parents)
    else:
        from app.config import CHILD_OVERLAP_WORDS, CHILD_WORDS

        children = parents_to_children(
            parents,
            size=child_words or CHILD_WORDS,
            overlap=overlap if overlap is not None else CHILD_OVERLAP_WORDS,
        )
    return parents, children


def write_manifest(entries: list[Entry], path: Path = MANIFEST_PATH) -> None:
    manifest = {
        "count": len(entries),
        "entries": [
            {
                "scp_id": entry.scp_id,
                "title": entry.title,
                "url": entry.url,
                "object_class": entry.object_class,
                "sections": [section.name for section in entry.sections],
                "word_count": entry.word_count,
            }
            for entry in entries
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def read_manifest(path: Path = MANIFEST_PATH) -> dict:
    if not path.exists():
        return {"count": 0, "entries": []}
    return json.loads(path.read_text(encoding="utf-8"))
