"""Chunking, tokenising and the on-disk entry format."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunker import (  # noqa: E402
    build_header,
    entry_to_parents,
    parents_to_children,
    split_into_windows,
)
from app.document_loader import read_entry, write_entry  # noqa: E402
from app.models import Entry, Section  # noqa: E402
from app.tokenizer import tokenize  # noqa: E402


class TestWindows:
    def test_short_text_is_one_window(self):
        assert split_into_windows("one two three", size=250, overlap=50) == [(0, 3)]

    def test_empty_text_has_no_windows(self):
        assert split_into_windows("", size=250, overlap=50) == []

    def test_windows_overlap(self):
        text = " ".join(f"word{i}" for i in range(1000))
        windows = split_into_windows(text, size=250, overlap=50)
        assert windows[0] == (0, 250)
        # The stride is size - overlap, so consecutive windows share 50 words.
        assert windows[1][0] == windows[0][1] - 50
        assert windows[-1][1] == 1000

    def test_cuts_land_on_sentence_boundaries(self):
        text = " ".join(["Sentence number one is here."] * 200)
        for _start, end in split_into_windows(text, size=100, overlap=20):
            assert text.split()[end - 1].endswith(".")


class TestParents:
    def test_one_parent_per_section(self):
        entry = Entry(
            scp_id="SCP-002",
            title='The "Living" Room',
            url="https://scp-wiki.wikidot.com/scp-002",
            object_class="Euclid",
            sections=[
                Section("Special Containment Procedures", "Keep it powered."),
                Section("Description", "It is a room."),
            ],
        )
        parents = entry_to_parents(entry)
        assert [parent.section for parent in parents] == [
            "Special Containment Procedures",
            "Description",
        ]
        assert parents[0].header == (
            'SCP-002 - The "Living" Room | Object Class: Euclid | '
            "Special Containment Procedures"
        )

    def test_long_sections_are_split_into_capped_parents(self):
        entry = Entry(
            scp_id="SCP-002",
            title="T",
            url="u",
            object_class="Euclid",
            sections=[Section("Description", " ".join(["word"] * 900))],
        )
        parents = entry_to_parents(entry, max_words=350)
        assert len(parents) == 3
        assert all(parent.word_count <= 350 for parent in parents)

    def test_repeated_section_names_stay_unique(self):
        entry = Entry(
            scp_id="SCP-004",
            title="T",
            url="u",
            object_class="Safe",
            sections=[
                Section("Description", "First."),
                Section("Description", "Second."),
            ],
        )
        parents = entry_to_parents(entry)
        assert len({parent.parent_id for parent in parents}) == 2

    def test_header_without_title_or_class(self):
        assert build_header("SCP-001", "", "", "Description") == (
            "SCP-001 | Description"
        )


class TestChildren:
    def test_children_carry_the_parent_header(self):
        entry = Entry(
            scp_id="SCP-002",
            title="Room",
            url="u",
            object_class="Euclid",
            sections=[Section("Description", "A room that grows.")],
        )
        parents = entry_to_parents(entry)
        children = parents_to_children(parents)
        assert children
        assert children[0].header == parents[0].header
        assert children[0].embed_text.startswith(parents[0].header)


class TestEntryRoundTrip:
    def test_write_then_read(self, tmp_path):
        entry = Entry(
            scp_id="SCP-002",
            title='The "Living" Room',
            url="https://scp-wiki.wikidot.com/scp-002",
            object_class="Euclid",
            sections=[
                Section("Special Containment Procedures", "Keep it powered."),
                Section("Description", "It is a room."),
            ],
        )
        path = tmp_path / "scp-002.txt"
        write_entry(entry, path)
        loaded = read_entry(path)
        assert loaded.scp_id == "SCP-002"
        assert loaded.title == 'The "Living" Room'
        assert loaded.object_class == "Euclid"
        assert [section.name for section in loaded.sections] == [
            "Special Containment Procedures",
            "Description",
        ]
        assert loaded.sections[0].text == "Keep it powered."


class TestTokenizer:
    def test_keeps_the_scp_id_whole_and_splits_it(self):
        tokens = tokenize("SCP-173")
        assert "scp-173" in tokens
        assert "scp" in tokens
        assert "173" in tokens

    def test_lowercases_and_drops_stopwords(self):
        assert tokenize("What is the Object Class?") == ["object", "class"]

    def test_keeps_stopwords_when_asked(self):
        assert "the" in tokenize("the object", keep_stopwords=True)
