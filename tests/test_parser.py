"""Parser tests: the wiki markup is the fiddly part, so it gets the most cover."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.parser import (  # noqa: E402
    LABEL_RE,
    _html_to_text,
    _normalise_label,
    parse_index,
    split_sections,
)


def labels(text: str) -> list[str]:
    return [match.group(1) for match in LABEL_RE.finditer(text)]


class TestLabelDetection:
    def test_colon_inside_the_bold_markers(self):
        assert labels("\x01Description:\x02 The room.") == ["Description"]

    def test_colon_outside_the_bold_markers(self):
        assert labels("\x01Description\x02: The room.") == ["Description"]

    def test_no_colon_at_all(self):
        assert labels("\x01Description\x02 The room.") == ["Description"]

    def test_nested_bold_markers(self):
        assert labels("\x01\x01Description\x02\x02 The room.") == ["Description"]

    def test_label_must_span_the_whole_bold_element(self):
        # A bold word in the middle of a sentence is not a section lead-in.
        assert labels("The \x01Description\x02 of the object.") == []

    def test_label_must_start_a_line(self):
        assert labels("text \x01Description:\x02 more") == []

    def test_case_insensitive(self):
        # The label keeps the casing the entry used.
        assert labels("\x01SPECIAL CONTAINMENT PROCEDURES:\x02 ...") == [
            "SPECIAL CONTAINMENT PROCEDURES"
        ]


class TestSplitSections:
    def test_splits_on_labels(self):
        text = (
            "\x01Item #:\x02 SCP-002\n"
            "\x01Object Class:\x02 Euclid\n"
            "\x01Special Containment Procedures:\x02 Keep it powered.\n"
            "\x01Description:\x02 It is a room."
        )
        sections, object_class = split_sections(text)
        assert object_class == "Euclid"
        assert [section.name for section in sections] == [
            "Special Containment Procedures",
            "Description",
        ]
        assert sections[1].text == "It is a room."

    def test_entry_without_labels_becomes_one_section(self):
        sections, object_class = split_sections("Just a narrative entry.")
        assert object_class == ""
        assert len(sections) == 1
        assert sections[0].text == "Just a narrative entry."

    def test_legacy_containment_class_is_the_object_class(self):
        text = (
            "Item#: 192\n"
            "\x01Containment Class:\x02 safe\n"
            "\x01Special Containment Procedures:\x02 Stored safely."
        )
        sections, object_class = split_sections(text)
        assert object_class == "safe"
        assert [section.name for section in sections] == [
            "Special Containment Procedures"
        ]

    def test_entry_is_never_dropped(self):
        # Every label is metadata, so the entry has to survive as a section
        # rather than disappear from the corpus.
        text = "\x01Item #:\x02 SCP-907\n\x01Object Class:\x02 Asset"
        sections, object_class = split_sections(text)
        assert sections
        assert sections[0].text


class TestNormaliseLabel:
    def test_aliases(self):
        assert _normalise_label("Item #") == "item"
        assert _normalise_label("Object Class") == "object class"
        assert _normalise_label("Containment Class") == "containment class"
        assert _normalise_label("Special Containment Procedures") == "containment"


class TestHtmlToText:
    def test_strips_tags_and_keeps_bold_markers(self):
        html = "<p><strong>Description:</strong> A room.</p>"
        assert "\x01Description:\x02" in _html_to_text(html)

    def test_removes_wikidot_chrome(self):
        html = (
            "<p>Body.</p>"
            '<p>view Mulhausen Report docid:00.023.603</p>'
            "<p>{$secondary-class}</p>"
        )
        text = _html_to_text(html)
        assert "docid" not in text
        assert "{$" not in text
        assert "Body." in text

    def test_leaves_no_dangling_tags(self):
        html = "<div><p>Body.</p><div "
        assert "<div" not in _html_to_text(html)


class TestParseIndex:
    def test_reads_id_and_title(self):
        html = '<li><a href="/scp-002">SCP-002</a> - The "Living" Room</li>'
        assert parse_index(html) == {"002": 'The "Living" Room'}

    def test_keeps_entries_whose_title_is_wrapped_in_a_tag(self):
        # The old regex dropped these entries from the corpus entirely.
        html = (
            '<li><a href="/scp-055">SCP-055</a> - '
            '<span style="white-space: pre-wrap;">[unknown]</span></li>'
        )
        assert parse_index(html) == {"055": ""}

    def test_ignores_non_series_links(self):
        html = '<li><a href="/scp-series-1">SCP Series 1</a></li><li><a href="/tale">Tales</a></li>'
        assert parse_index(html) == {}
