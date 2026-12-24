"""Hybrid retrieval: FAISS cosine + BM25, fused with Reciprocal Rank Fusion.

Why hybrid: Nomic blurs rare proper nouns (SCP-173, Mulhausen, Keter) across
thousands of entries, while BM25 blurs paraphrase. RRF merges the two ranked
lists without having to calibrate two incomparable score scales.

There is also an exact-id fast path: a question that names "SCP-002" should
never be answered from a semantically similar neighbour.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from app.config import (
    MAX_CHILDREN_PER_ENTRY,
    MAX_CHILDREN_PER_PARENT,
    MAX_PARENTS_PER_ENTRY,
    RETRIEVE_TOP_K,
    RRF_K,
    TOP_CHILDREN,
    TOP_PARENTS,
)
from app.models import Parent
from app.tokenizer import tokenize
from app.vector_store import VectorStore

_SCP_ID_RE = re.compile(r"\bscp[\s\-_]*(\d{3})\b", re.IGNORECASE)
_OBJECT_CLASS_RE = re.compile(r"\bobject\s*class\b", re.IGNORECASE)

# How much a second matching chunk from the same parent adds to that parent's
# score. Fused RRF scores sit around 0.03 and neighbouring ranks differ by
# ~0.003, so this is a tie-breaker, not a ranking signal.
EXTRA_CHILD_BONUS = 0.001

# When a question names an entry, these are the sections that answer it best.
# The list is only a tie-breaker - token overlap still comes first.
_SECTION_PRIORITY = [
    "description",
    "special containment procedures",
    "containment",
    "object class",
    "addendum",
    "note",
    "background",
]


def _section_key(section: str) -> str:
    """The section name without its "(part N)" suffix."""
    return re.sub(r"\s*\(part \d+\)\s*$", "", section).strip()


# What a question is about, in priority order. The first pattern that fires
# names the section the question is asking for.
_FOCUS_PATTERNS = [
    (
        "containment",
        re.compile(
            r"\b(contain(?:ed|ment|s)?|handling|handle|stored|storage|"
            r"procedure|procedures)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "object class",
        re.compile(
            r"\b(object class|classification|reclassif\w*|safe|euclid|keter|thaumiel)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "addendum",
        re.compile(
            r"\b(addendum|update|updated|added|addition|revision|amend\w*|log)\b",
            re.IGNORECASE,
        ),
    ),
]


def _question_focus(question: str) -> str | None:
    """Which section the question is asking about, if we can tell."""
    for focus, pattern in _FOCUS_PATTERNS:
        if pattern.search(question):
            return focus
    return None


def _focus_rank(section_key: str, focus: str | None) -> int:
    """0 if the section is the one the question is about, 1 otherwise."""
    if focus is None:
        return 0
    return 0 if focus in section_key.lower() else 1


def _section_priority(section: str) -> tuple[int, int]:
    """Rank a section name: lower is more likely to answer a plain question.

    Returns (section rank, part number), so the first part of a section that
    was split across several parents comes before the later parts.
    """
    lowered = section.lower()
    part = 0
    match = re.search(r"\(part (\d+)\)", lowered)
    if match:
        part = int(match.group(1))
    for index, name in enumerate(_SECTION_PRIORITY):
        if name in lowered:
            return index, part
    return len(_SECTION_PRIORITY), part


@dataclass
class RetrievedParent:
    parent: Parent
    score: float
    sources: list[str] = field(default_factory=list)

    @property
    def header(self) -> str:
        return self.parent.header

    @property
    def text(self) -> str:
        return self.parent.text


class HybridRetriever:
    def __init__(self, store: VectorStore, embeddings):
        self.store = store
        self.embeddings = embeddings
        self._query_cache: dict[str, list[float]] = {}

    # ------------------------------------------------------------ helpers
    def _embed_query(self, question: str) -> list[float]:
        if question not in self._query_cache:
            self._query_cache[question] = self.embeddings.embed_query(question)
        return self._query_cache[question]

    def _object_class_parent(self, scp_id: str) -> Parent | None:
        parents = self.store.parents_for_scp(scp_id)
        if not parents:
            return None
        object_class = parents[0].object_class
        if not object_class:
            return None
        title = parents[0].title
        return Parent(
            parent_id=f"{scp_id}::Object Class",
            scp_id=scp_id,
            title=title,
            object_class=object_class,
            section="Object Class",
            text=object_class,
            header=(
                f"{scp_id} - {title} | Object Class: {object_class}"
                if title
                else f"{scp_id} | Object Class: {object_class}"
            ),
            word_count=len(object_class.split()),
        )

    def _fast_path(self, question: str, top_parents: int) -> list[RetrievedParent]:
        """Answer straight from the named entries.

        A question can name more than one entry ("compare SCP-002 and
        SCP-096"), so every id in the question is served - the first one gets
        the larger share of the context.

        Two things decide which sections come back: what the question is
        *about* ("how is it contained" wants the containment procedures, not
        the description) and how much of the question's vocabulary the section
        happens to contain. Token overlap alone is a poor proxy for the first
        - the question rarely uses the entry's own words - so the question's
        focus comes first.
        """
        scp_ids: list[str] = []
        for number in _SCP_ID_RE.findall(question):
            scp_id = f"SCP-{number}"
            if scp_id not in scp_ids and self.store.parents_for_scp(scp_id):
                scp_ids.append(scp_id)
        if not scp_ids:
            return []

        query_tokens = set(tokenize(question))
        focus = _question_focus(question)
        results: list[RetrievedParent] = []

        # The first entry named gets the larger share of the context.
        share = top_parents if len(scp_ids) == 1 else max(1, top_parents // 2)
        for position, scp_id in enumerate(scp_ids):
            limit = share if position == 0 else top_parents - len(results)
            if limit <= 0:
                break

            # Group the parents by section, so a long section that was split
            # into parts cannot take every slot on its own.
            groups: dict[str, list[tuple[float, Parent]]] = {}
            for parent in self.store.parents_for_scp(scp_id):
                overlap = len(query_tokens & set(tokenize(parent.text)))
                key = _section_key(parent.section)
                groups.setdefault(key, []).append((float(overlap), parent))

            ordered = []
            for key, parts in groups.items():
                parts.sort(
                    key=lambda item: (_section_priority(item[1].section), item[1].parent_id)
                )
                best = max(overlap for overlap, _parent in parts)
                # The section the question is about comes first; after that,
                # the generic section order (Description, Containment, ...)
                # decides, and token overlap only breaks the remaining ties.
                priority = _section_priority(parts[0][1].section)[0]
                ordered.append(
                    (_focus_rank(key, focus), priority, -best, key, parts, best)
                )
            ordered.sort(key=lambda item: item[:4])

            # The best part of each section first...
            picked: list[tuple[Parent, float]] = []
            for _rank, _priority, _overlap, _key, parts, best in ordered:
                if len(picked) >= limit:
                    break
                picked.append((parts[0][1], best))

            # ...and only then the remaining parts of those sections.
            if len(picked) < limit:
                spare = [
                    (parent, best)
                    for _rank, _priority, _overlap, _key, parts, best in ordered
                    for _overlap, parent in parts[1:]
                ]
                spare.sort(key=lambda item: -item[0].word_count)
                picked.extend(spare[: limit - len(picked)])

            results.extend(
                RetrievedParent(parent=parent, score=-best, sources=["fast-path"])
                for parent, best in picked
            )

        if _OBJECT_CLASS_RE.search(question):
            object_parent = self._object_class_parent(scp_ids[0])
            if object_parent is not None:
                results.insert(0, RetrievedParent(object_parent, 0.0, ["fast-path"]))
        return results[: top_parents + 1]

    # ----------------------------------------------------------- search
    def retrieve(
        self,
        question: str,
        top_parents: int = TOP_PARENTS,
        top_children: int = TOP_CHILDREN,
    ) -> tuple[list[RetrievedParent], dict]:
        diagnostics: dict = {"question": question}

        fast = self._fast_path(question, top_parents)
        if fast:
            diagnostics["path"] = "fast-path"
            diagnostics["scp_ids"] = sorted({item.parent.scp_id for item in fast})
            diagnostics["parents"] = [item.parent.parent_id for item in fast]
            return fast, diagnostics

        query_vector = self._embed_query(question)
        vector_hits = self.store.search_vector(np.asarray(query_vector), k=RETRIEVE_TOP_K)
        lexical_hits = self.store.search_bm25(question, k=RETRIEVE_TOP_K)

        diagnostics["vector_top"] = vector_hits[0][1] if vector_hits else None
        diagnostics["bm25_top"] = lexical_hits[0][1] if lexical_hits else None

        # Reciprocal Rank Fusion.
        fused: dict[int, float] = {}
        sources: dict[int, set[str]] = {}
        for label, hits in (("vector", vector_hits), ("bm25", lexical_hits)):
            for rank, (chunk_index, _score) in enumerate(hits, start=1):
                fused[chunk_index] = fused.get(chunk_index, 0.0) + 1.0 / (RRF_K + rank)
                sources.setdefault(chunk_index, set()).add(label)

        ranked = sorted(fused.items(), key=lambda item: -item[1])

        # Diversity cap: one long entry (SCP-3008 has dozens of chunks) must not
        # take every slot in the child list.
        selected: list[tuple[int, float]] = []
        per_parent: dict[str, int] = {}
        per_entry: dict[str, int] = {}
        for chunk_index, score in ranked:
            if len(selected) >= top_children:
                break
            chunk = self.store.chunks[chunk_index]
            if per_parent.get(chunk.parent_id, 0) >= MAX_CHILDREN_PER_PARENT:
                continue
            if per_entry.get(chunk.scp_id, 0) >= MAX_CHILDREN_PER_ENTRY:
                continue
            selected.append((chunk_index, score))
            per_parent[chunk.parent_id] = per_parent.get(chunk.parent_id, 0) + 1
            per_entry[chunk.scp_id] = per_entry.get(chunk.scp_id, 0) + 1

        # Map the selected children back to their parent sections and dedupe.
        # The best child decides how good a parent is; further children from
        # the same parent add a little, but a lot. Summing instead would let a
        # parent that happens to have several mediocre children outrank the
        # one best match.
        best_score: dict[str, float] = {}
        child_count: dict[str, int] = {}
        by_parent: dict[str, RetrievedParent] = {}
        for chunk_index, score in selected:
            chunk = self.store.chunks[chunk_index]
            existing = by_parent.get(chunk.parent_id)
            if existing is None:
                parent = self.store.parents_by_id[chunk.parent_id]
                by_parent[chunk.parent_id] = RetrievedParent(
                    parent=parent, score=score, sources=sorted(sources[chunk_index])
                )
                best_score[chunk.parent_id] = score
                child_count[chunk.parent_id] = 1
            else:
                best_score[chunk.parent_id] = max(best_score[chunk.parent_id], score)
                child_count[chunk.parent_id] += 1
                existing.sources = sorted(set(existing.sources) | sources[chunk_index])

        for parent_id, item in by_parent.items():
            item.score = best_score[parent_id] + EXTRA_CHILD_BONUS * (
                child_count[parent_id] - 1
            )

        ranked_parents = sorted(by_parent.values(), key=lambda item: -item.score)

        # A single entry must not fill the whole context.
        results: list[RetrievedParent] = []
        per_entry: dict[str, int] = {}
        for item in ranked_parents:
            if len(results) >= top_parents:
                break
            if per_entry.get(item.parent.scp_id, 0) >= MAX_PARENTS_PER_ENTRY:
                continue
            results.append(item)
            per_entry[item.parent.scp_id] = per_entry.get(item.parent.scp_id, 0) + 1

        diagnostics["path"] = "hybrid"
        diagnostics["parents"] = [item.parent.parent_id for item in results]
        diagnostics["scores"] = [round(item.score, 5) for item in results]
        return results, diagnostics
