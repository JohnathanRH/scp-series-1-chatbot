"""RAGAS helpers: references, abstention detection, question selection.

These need no model and no index, so they run in a second.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import Entry, Section  # noqa: E402
from app.ragas_eval import (  # noqa: E402
    RagSample,
    build_reference,
    is_abstention,
)
from scripts.run_eval import load_questions  # noqa: E402
from scripts.run_ragas import _usable, select_questions  # noqa: E402


def make_entry(scp_id="SCP-002", object_class="Euclid"):
    return Entry(
        scp_id=scp_id,
        title="The Living Room",
        object_class=object_class,
        url="",
        sections=[
            Section(
                name="Description",
                text=(
                    "SCP-002 resembles a tumorous, fleshy growth. "
                    "It is Euclid class."
                ),
            ),
            Section(
                name="Special Containment Procedures",
                text=(
                    "SCP-002 is kept in a sealed chamber at all times. "
                    "Personnel must not enter without approval."
                ),
            ),
        ],
    )


def test_reference_prefers_an_explicit_one():
    question = {"q": "What is SCP-002?", "reference": "Hand written answer."}
    assert build_reference(question, make_entry()) == "Hand written answer."


def test_reference_for_an_object_class_question():
    question = {"q": "Class of SCP-002?", "type": "object_class"}
    reference = build_reference(question, make_entry())
    assert reference == "The object class of SCP-002 is Euclid."


def test_reference_for_a_cross_entry_object_class_question():
    """A comparison question is not type "object_class", but it still needs one.

    Without this the reference falls back to a bare word - the object class
    with no sentence around it - which the context-recall metric then scores
    against the retrieved text, where the class never appears.
    """
    question = {
        "q": "Compare the object classes of SCP-002 and SCP-096.",
        "type": "cross_entry",
        "expect_sections": ["object class"],
    }
    assert build_reference(question, make_entry()) == (
        "The object class of SCP-002 is Euclid."
    )


def test_an_addendum_is_found_under_its_numbered_name():
    """The wiki calls them "Addendum A", "Addendum 100-A", "Addendum SCP-999-A"."""
    entry = make_entry()
    entry.sections.append(Section(name="Addendum 100-A", text="A note on the door."))
    question = {
        "q": "What was added in the addendum to SCP-100?",
        "type": "addendum",
        "expect_sections": ["addendum"],
        "expect_keywords": ["note"],
    }
    reference = build_reference(question, entry)
    assert "note on the door" in reference.lower()
    assert "tumorous" not in reference.lower()


def test_reference_comes_from_the_expected_section():
    question = {
        "q": "How is SCP-002 contained?",
        "expect_sections": ["containment"],
        "expect_keywords": ["sealed chamber"],
    }
    reference = build_reference(question, make_entry())
    # The containment section, not the description.
    assert "sealed chamber" in reference
    assert "tumorous" not in reference


def test_reference_is_empty_without_an_entry():
    question = {"q": "Who won the 2022 World Cup?", "type": "out_of_corpus"}
    assert build_reference(question, None) == ""


def test_a_cached_reference_is_rebuilt_not_reused():
    """A stale cached reference would score the run against the wrong thing."""
    from scripts.run_ragas import refresh_references

    sample = RagSample(
        question="Class of SCP-002?",
        answer="Euclid.",
        contexts=["..."],
        reference="a stale reference",
        scp_id="SCP-002",
        type="object_class",
    )
    questions = [{"q": "Class of SCP-002?", "type": "object_class"}]
    refresh_references([sample], questions)
    assert sample.reference == "The object class of SCP-002 is Euclid."


def test_a_cached_context_is_rebuilt_with_its_label():
    """The judge has to see the label the model was given.

    The prompt hands the model "[header]\\ntext" and asks it to cite the
    label. Judging the bare text makes the judge unable to tell an Addendum
    from a Description, and punishes the model for saying which section it
    read.
    """
    from scripts.run_ragas import refresh_contexts

    class FakeParent:
        header = "SCP-002 - The Living Room | Description"
        text = "SCP-002 resembles a tumorous, fleshy growth."

    class FakeRetriever:
        def retrieve(self, question, top_parents):
            return [FakeParent()], {}

    class FakeChain:
        retriever = FakeRetriever()
        top_parents = 3

    sample = RagSample(
        question="Describe SCP-002.",
        answer="A growth.",
        contexts=["SCP-002 resembles a tumorous, fleshy growth."],
        reference="...",
        sources=["SCP-002 - The Living Room | Description"],
    )
    refresh_contexts(FakeChain(), [sample])
    assert sample.contexts == [
        "[SCP-002 - The Living Room | Description]\n"
        "SCP-002 resembles a tumorous, fleshy growth."
    ]


def test_abstention_detection():
    assert is_abstention("I don't know.")
    assert is_abstention("That is not in the archive.")
    assert not is_abstention("SCP-002 is Euclid class.")


def test_unusable_scores_are_dropped():
    assert _usable(0.5) == 0.5
    assert _usable(None) is None
    assert _usable(float("nan")) is None
    assert _usable("not a number") is None


def test_select_questions_is_stratified():
    questions = load_questions()
    chosen = select_questions(questions, 1)
    kinds = [question["type"] for question in chosen]
    # One question per type, no type twice.
    assert len(kinds) == len(set(kinds))
    assert set(kinds) == {question["type"] for question in questions}
    # The chosen questions are the first of their type.
    for question in chosen:
        first = next(q for q in questions if q["type"] == question["type"])
        assert question == first


def test_select_questions_without_a_limit_keeps_everything():
    questions = load_questions()
    assert select_questions(questions, None) == questions
