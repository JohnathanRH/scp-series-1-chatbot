"""The Gemini judge: schema conversion, payload shape, provider selection.

None of these tests call the network. They check the parts of the judge that
have to be right before a request is worth sending - the response schema is
in a dialect Gemini accepts, the generation config asks for structured
output without a thinking trace, and the provider selection picks the judge
that was asked for.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from app.ragas_eval import (  # noqa: E402
    GeminiEmbeddings,
    GeminiJudgeLLM,
    _gemini_schema,
    _is_daily_quota,
    _quota_reset_hint,
    _retry_after_seconds,
    build_the_embeddings,
    build_the_judge,
)


class _Item(BaseModel):
    statement: str = Field(..., description="the statement")
    verdict: int = Field(..., description="1 or 0")


class _Output(BaseModel):
    items: list[_Item] = Field(..., description="the judgements")


def test_schema_drops_the_keywords_gemini_rejects():
    schema = _gemini_schema(_Output)
    assert "additionalProperties" not in str(schema)
    assert "title" not in str(schema)
    assert "$defs" not in str(schema)


def test_schema_inlines_the_definitions():
    """Gemini does not follow ``$ref``, so the nested model has to be inlined."""
    schema = _gemini_schema(_Output)
    array = schema["properties"]["items"]
    element = array["items"]
    assert "$ref" not in str(element)
    assert element["properties"]["statement"]["type"] == "string"
    assert element["properties"]["verdict"]["type"] == "integer"


def test_schema_marks_every_property_required():
    """Gemini rejects a property that is not in ``required``."""
    schema = _gemini_schema(_Output)
    assert set(schema["required"]) == set(schema["properties"])
    assert "items" in schema["required"]


def test_payload_asks_for_structured_output_without_thinking():
    llm = GeminiJudgeLLM(model="gemini-test", api_key="key", thinking_budget=0)
    payload = llm._payload("judge this", _Output)

    config = payload["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseSchema"]["type"] == "object"
    assert config["thinkingConfig"] == {"thinkingBudget": 0}
    assert payload["contents"][0]["role"] == "user"


def test_a_negative_thinking_budget_lets_gemini_think():
    llm = GeminiJudgeLLM(model="gemini-test", api_key="key", thinking_budget=-1)
    payload = llm._payload("judge this", _Output)
    assert "thinkingConfig" not in payload["generationConfig"]


def test_the_judge_is_gemini_by_default():
    judge = build_the_judge("gemini")
    assert isinstance(judge, GeminiJudgeLLM)
    assert judge.provider == "google"


def test_the_local_judge_is_still_selectable():
    """Kept as the baseline for measuring the self-judging bias."""
    judge = build_the_judge("local")
    assert not isinstance(judge, GeminiJudgeLLM)


def test_an_unknown_judge_provider_is_rejected():
    try:
        build_the_judge("gpt-9")
    except ValueError as error:
        assert "gpt-9" in str(error)
    else:
        raise AssertionError("an unknown judge provider should raise")


def test_the_embeddings_follow_the_judge():
    """A Gemini judge must not score against the local embedding space."""
    embeddings = build_the_embeddings("gemini")
    assert isinstance(embeddings, GeminiEmbeddings)


def test_the_daily_quota_is_told_apart_from_a_rate_limit():
    """The daily cap resets in hours - retrying for minutes cannot help."""
    daily = (
        "You exceeded your current quota. Quota exceeded for metric: "
        "generate_content_free_tier_requests, limit: 20, model: gemini-3-flash, "
        "description: Generate content requests per day limit exceeded on Free "
        "Tier. Please retry in 14h56m35.9s."
    )
    assert _is_daily_quota(daily)

    per_minute = (
        "Resource has been exhausted (e.g. check quota). "
        "Quota exceeded for quota metric: Generate content requests per minute"
    )
    assert not _is_daily_quota(per_minute)


def test_the_quota_reset_hint_reads_the_reset_time():
    body = "Quota exceeded ... Please retry in 14h56m35.9s."
    assert _quota_reset_hint(body) == "resets in 14h56m"
    assert "no reset time" in _quota_reset_hint("nothing useful here")


def test_the_retry_hint_reads_the_wait_the_api_asked_for():
    """A per-minute cap says "29s" - waiting that long beats any backoff."""
    assert _retry_after_seconds("Please retry in 29.200490386s.") == pytest.approx(
        29.2, rel=1e-4
    )
    assert _retry_after_seconds("Please retry in 2h50m47.290564439s.") == pytest.approx(
        10247.29, rel=1e-4
    )
    assert _retry_after_seconds("no hint here") is None
