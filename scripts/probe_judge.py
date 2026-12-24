"""Measure one judge call: latency, validity, token counts."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import instructor  # noqa: E402
from openai import OpenAI  # noqa: E402

from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL  # noqa: E402

client = OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)

SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "reason": {"type": "string"},
                    "verdict": {"type": "integer"},
                },
                "required": ["statement", "reason", "verdict"],
            },
        }
    },
    "required": ["statements"],
}

PROMPT = (
    "Context:\n"
    'SCP-002 - The "Living" Room | Object Class: Euclid\n'
    "SCP-002 resembles a tumorous, fleshy growth with a volume of roughly 60 m3.\n\n"
    "Question: What is the object class of SCP-002?\n\n"
    "Answer: The object class of SCP-002 is Euclid.\n\n"
    "Your task is to judge the faithfulness of a series of statements based on a "
    "given context. For each statement you must return verdict as 1 if the "
    "statement can be directly inferred based on the context or 0 if it cannot.\n"
    "Statements: The object class of SCP-002 is Euclid."
)


def run(label: str, **kwargs):
    started = time.time()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=0,
        max_tokens=1024,
        **kwargs,
    )
    elapsed = time.time() - started
    message = response.choices[0].message
    content = message.content or ""
    print(f"--- {label}: {elapsed:.1f}s", flush=True)
    print(f"    content: {content[:300]}", flush=True)
    usage = response.usage
    print(
        f"    tokens: prompt={usage.prompt_tokens} completion={usage.completion_tokens}",
        flush=True,
    )
    reasoning = getattr(message, "reasoning_content", "") or ""
    print(f"    reasoning chars: {len(reasoning)}", flush=True)


if __name__ == "__main__":
    JSON_SCHEMA = {
        "type": "json_schema",
        "json_schema": {"name": "verdicts", "schema": SCHEMA, "strict": True},
    }
    run("plain, reasoning none", reasoning_effort="none")
    run("json_schema, reasoning none", reasoning_effort="none", response_format=JSON_SCHEMA)
    run("json_schema, no reasoning_effort", response_format=JSON_SCHEMA)
