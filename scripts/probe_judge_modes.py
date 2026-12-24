"""Which structured-output mode does LM Studio accept, and how fast?

    python scripts/probe_judge_modes.py

The RAGAS judge needs JSON out of the model. LM Studio (llama.cpp) supports
three ways of asking for it:

* ``json_object``   - response_format={"type": "json_object"}
* ``json_schema``  - response_format={"type": "json_schema", ...}
* grammar          - the llama.cpp grammar path, which instructor calls
                     "tool calling" / Mode.TOOLS

This measures each one: does the server accept it, how long does it take,
and does the answer parse as JSON.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI  # noqa: E402

from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL  # noqa: E402

client = OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)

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


def run(label: str, **kwargs):
    started = time.time()
    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            temperature=0,
            max_tokens=1024,
            reasoning_effort="none",
            **kwargs,
        )
    except Exception as error:  # the server rejected the request format
        print(f"--- {label}: REJECTED after {time.time() - started:.1f}s", flush=True)
        print(f"    {type(error).__name__}: {str(error)[:300]}", flush=True)
        return
    elapsed = time.time() - started
    content = response.choices[0].message.content or ""
    usage = response.usage
    print(f"--- {label}: {elapsed:.1f}s", flush=True)
    print(
        f"    tokens: prompt={usage.prompt_tokens} completion={usage.completion_tokens}",
        flush=True,
    )
    print(f"    content: {content[:200]}", flush=True)
    try:
        json.loads(content)
        print("    parses as JSON: yes", flush=True)
    except Exception:
        print("    parses as JSON: no", flush=True)


if __name__ == "__main__":
    run("json_object", response_format={"type": "json_object"})
    run(
        "json_schema",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "verdicts", "schema": SCHEMA, "strict": True},
        },
    )
