"""Retrieval: the exact-id fast path and the hybrid RRF fusion."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunker import build_header  # noqa: E402
from app.models import Child, Parent  # noqa: E402
from app.retrieval import (  # noqa: E402
    HybridRetriever,
    _focus_rank,
    _question_focus,
    _section_key,
)


def make_parent(scp_id, section, text, object_class="Safe"):
    title = f"{scp_id} entry"
    return Parent(
        parent_id=f"{scp_id}::{section}",
        scp_id=scp_id,
        title=title,
        object_class=object_class,
        section=section,
        text=text,
        header=build_header(scp_id, title, object_class, section),
        word_count=len(text.split()),
    )


def make_child(parent, index=0, body=None):
    return Child(
        chunk_id=f"{parent.parent_id}#{index}",
        parent_id=parent.parent_id,
        scp_id=parent.scp_id,
        header=parent.header,
        body=body if body is not None else parent.text,
        start_word=0,
    )


class FakeStore:
    """A tiny stand-in for the persisted index."""

    def __init__(self, parents, vector_hits=None, bm25_hits=None):
        self.parents = parents
        self.chunks = [make_child(parent, index) for index, parent in enumerate(parents)]
        self.parents_by_id = {parent.parent_id: parent for parent in parents}
        self.entries_by_scp = {}
        for parent in parents:
            self.entries_by_scp.setdefault(parent.scp_id, []).append(parent)
        self._vector_hits = vector_hits or []
        self._bm25_hits = bm25_hits or []

    def parents_for_scp(self, scp_id):
        return self.entries_by_scp.get(scp_id, [])

    def search_vector(self, vector, k):
        return self._vector_hits[:k]

    def search_bm25(self, query, k):
        return self._bm25_hits[:k]


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.1] * 8


@pytest.fixture
def store():
    return FakeStore(
        [
            make_parent("SCP-002", "Description", "A living room that grows."),
            make_parent(
                "SCP-002",
                "Special Containment Procedures",
                "Keep it connected to a power supply.",
            ),
            make_parent("SCP-173", "Description", "A concrete sculpture."),
        ]
    )


class TestQuestionFocus:
    def test_containment_questions(self):
        assert _question_focus("How is SCP-002 contained?") == "containment"
        assert _question_focus("What are the containment procedures?") == "containment"

    def test_object_class_questions(self):
        assert _question_focus("What is the object class of SCP-002?") == "object class"
        assert _question_focus("Is SCP-999 Safe, Euclid or Keter?") == "object class"

    def test_addendum_questions(self):
        assert _question_focus("What was added in the addendum to SCP-100?") == "addendum"

    def test_a_plain_question_has_no_focus(self):
        assert _question_focus("What is SCP-173?") is None

    def test_focus_rank_prefers_the_matching_section(self):
        assert _focus_rank("Special Containment Procedures", "containment") == 0
        assert _focus_rank("Description", "containment") == 1


class TestSectionKey:
    def test_the_part_suffix_is_dropped(self):
        assert _section_key("Description (part 2)") == "Description"
        assert _section_key("Description") == "Description"


class TestFastPath:
    def test_named_entry_is_answered_from_that_entry(self, store):
        retriever = HybridRetriever(store, FakeEmbeddings())
        results, diagnostics = retriever.retrieve("What is SCP-173?")
        assert diagnostics["path"] == "fast-path"
        assert {item.parent.scp_id for item in results} == {"SCP-173"}

    def test_object_class_question_gets_the_class(self, store):
        retriever = HybridRetriever(store, FakeEmbeddings())
        results, _diagnostics = retriever.retrieve("What is the object class of SCP-002?")
        assert results[0].parent.section == "Object Class"
        assert results[0].parent.text == "Safe"

    def test_description_is_preferred_over_other_sections(self, store):
        retriever = HybridRetriever(store, FakeEmbeddings())
        results, _diagnostics = retriever.retrieve("Tell me about SCP-002")
        assert results[0].parent.section == "Description"

    def test_unknown_id_falls_through_to_hybrid(self, store):
        retriever = HybridRetriever(store, FakeEmbeddings())
        _results, diagnostics = retriever.retrieve("Tell me about SCP-999")
        assert diagnostics["path"] == "hybrid"

    def test_a_long_section_cannot_take_every_slot(self):
        # The bug this guards: three parts of the Description filled the whole
        # context, so the containment procedures never reached the prompt.
        parents = [
            make_parent("SCP-100", "Description", "description text"),
            make_parent("SCP-100", "Description (part 2)", "more description"),
            make_parent("SCP-100", "Description (part 3)", "even more"),
            make_parent(
                "SCP-100",
                "Special Containment Procedures",
                "Keep it in a box, signed by two people.",
            ),
        ]
        store = FakeStore(parents)
        retriever = HybridRetriever(store, FakeEmbeddings())
        results, _diagnostics = retriever.retrieve("How is SCP-100 contained?")
        sections = [item.parent.section for item in results]
        assert "Special Containment Procedures" in sections
        # One part per section before any second part.
        assert sections.count("Description") == 1


class TestHybrid:
    def test_rrf_merges_both_rank_lists(self):
        parents = [
            make_parent("SCP-100", "Description", "first"),
            make_parent("SCP-200", "Description", "second"),
        ]
        store = FakeStore(
            parents, vector_hits=[(0, 0.9)], bm25_hits=[(1, 12.0)]
        )
        retriever = HybridRetriever(store, FakeEmbeddings())
        results, diagnostics = retriever.retrieve("something about rooms")
        assert diagnostics["path"] == "hybrid"
        assert len(results) == 2
        # Both children were ranked first in one list, so the RRF scores tie.
        assert results[0].score == pytest.approx(results[1].score)

    def test_one_entry_cannot_take_every_child_slot(self):
        # Four chunks of one parent and one of another.
        parents = [
            make_parent("SCP-300", "Description", "long entry"),
            make_parent("SCP-301", "Description", "other entry"),
        ]
        store = FakeStore(parents)
        store.chunks = [
            make_child(parents[0], index) for index in range(4)
        ] + [make_child(parents[1], 4)]
        store.parents_by_id = {parent.parent_id: parent for parent in parents}
        store._vector_hits = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (4, 0.5)]
        store._bm25_hits = []

        retriever = HybridRetriever(store, FakeEmbeddings())
        results, _diagnostics = retriever.retrieve("rooms")
        scp_ids = [item.parent.scp_id for item in results]
        # The diversity cap keeps a long entry from crowding the other one out.
        assert scp_ids.count("SCP-300") < scp_ids.count("SCP-300") + scp_ids.count(
            "SCP-301"
        )
        assert "SCP-301" in scp_ids

    def test_one_entry_cannot_take_every_parent_slot(self):
        # One entry with four different sections, plus a rival entry.
        parents = [
            make_parent("SCP-300", "Description", "long entry"),
            make_parent("SCP-300", "Special Containment Procedures", "keep it"),
            make_parent("SCP-300", "Addendum", "and later"),
            make_parent("SCP-300", "Note", "a note"),
            make_parent("SCP-301", "Description", "other entry"),
        ]
        store = FakeStore(parents)
        store._vector_hits = [(index, 0.9 - index * 0.1) for index in range(5)]
        store._bm25_hits = []

        retriever = HybridRetriever(store, FakeEmbeddings())
        results, _diagnostics = retriever.retrieve("rooms", top_parents=3)
        scp_ids = [item.parent.scp_id for item in results]
        # The best entry may take two of the three slots, but not all of them.
        assert scp_ids.count("SCP-300") <= 2
        assert "SCP-301" in scp_ids
