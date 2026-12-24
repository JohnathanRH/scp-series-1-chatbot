"""RAGAS evaluation of the RAG pipeline.

RAGAS scores a RAG pipeline on two axes that our own retrieval metrics cannot
see:

* **generation quality** - is the answer grounded in the retrieved context
  (faithfulness), and does it actually address the question (answer
  relevancy)?
* **context quality** - is what we retrieved the right stuff (context
  precision), and does it contain the answer (context recall)?

The judge is Gemini, not the model that wrote the answers. A model grading
its own output flatters itself - the answers come from the local Qwen3.5-2B,
so a different model family does the scoring.

Two things have to be right for the judge to work at all:

1. **The answer must come back structured.** RAGAS hands the model a prompt
   and a pydantic response model and wants the model back. Gemini's
   ``generateContent`` does exactly that with a ``responseSchema``, so the
   structure is enforced by the API rather than by a parser that has to
   repair whatever came back.
2. **The judge must not think.** Gemini 2.5 and up are thinking models, and
   the judge's tasks (is this statement supported? is this context useful?)
   do not need a trace. ``JUDGE_THINKING_BUDGET`` is 0 by default.

The local model is still available as a judge (``JUDGE_PROVIDER=local``), but
only to measure how much the self-judging flattered it.

See docs/DESIGN.md section 9 for the measured numbers.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
import time
import typing as t
from dataclasses import dataclass, field
from pathlib import Path

import instructor
import requests
from openai import OpenAI
from pydantic import BaseModel, Field
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM

from app import config
from app.config import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    EVAL_DIR,
    GEMINI_API_KEY,
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    JUDGE_THINKING_BUDGET,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    REASONING_EFFORT,
)
from app.document_loader import load_entries
from app.models import Entry

# The judge's own token budget. It has to clear the model's thinking trace if
# reasoning is ever switched back on, but with reasoning off a few hundred
# tokens is plenty for the JSON the metrics ask for.
JUDGE_MAX_TOKENS = 1024

# RAGAS asks for this many generated questions per answer when scoring answer
# relevancy. The judge only ever returns one (the warning in the log says so),
# and asking for three triples the generation cost for no gain, so it is one.
JUDGE_STRICTNESS = 1

# Where the judge's responses are cached. Each provider gets its own cache
# directory, so a Gemini verdict and a local verdict never mix.
JUDGE_CACHE_DIR = EVAL_DIR / "ragas_cache"

# RAGAS's own default timeout is 180 seconds. That was sized for the local
# judge, where one call took 250-900 seconds; it is generous for Gemini, but
# keeping it high costs nothing and the local judge is still selectable.
JUDGE_TIMEOUT = 3600

# How many times to retry a transient Gemini failure (rate limit, busy model).
# Gemini answers in seconds, but a 503 "high demand" storm is common enough
# that a few extra attempts are worth it - each one is seconds, not minutes.
JUDGE_MAX_ATTEMPTS = 8

# The free tier's per-*day* cap is a different animal: the API says the quota
# resets in hours, and no amount of retrying inside a run will help.
_DAILY_QUOTA_MARKERS = ("per day", "requests per day", "perday")

# The free tier's per-*minute* cap is the opposite: it resets in seconds, so
# the answer is to slow down, not to give up. Some models allow as few as 5
# requests a minute, which RAGAS's own 4 concurrent workers blow straight
# through. ``JUDGE_MIN_INTERVAL`` puts a floor on the gap between two
# requests, globally - so the pace holds however many workers are running.
# 0 means "no pacing", which is right for a model with a generous quota.
JUDGE_MIN_INTERVAL = config.JUDGE_MIN_INTERVAL

# Shared by every judge instance, so the pacing is global rather than
# per-worker: four workers each waiting 13s would still be 18 requests a
# minute.
_PACE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def _pace() -> None:
    """Wait until the next request is allowed to go out."""
    global _LAST_REQUEST_AT
    if JUDGE_MIN_INTERVAL <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = _LAST_REQUEST_AT + JUDGE_MIN_INTERVAL - now
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_AT = time.monotonic()


def _is_daily_quota(body: str) -> bool:
    """Is this 429 the free tier's daily cap rather than a per-minute rate limit?

    The daily-cap message names a per-day limit and gives a reset time; the
    per-minute one does not. The daily cap is hopeless within a run, so it is
    worth telling apart.
    """
    lowered = body.lower()
    if not any(marker in lowered for marker in _DAILY_QUOTA_MARKERS):
        return False
    return "quota" in lowered


def _retry_after_seconds(body: str) -> float | None:
    """How long the API says to wait, if it says.

    The 429 carries "Please retry in 29.2s" (per-minute) or "in 2h50m"
    (daily). Waiting the time the API asks for is a far better guess than any
    fixed backoff.
    """
    match = re.search(r"retry in ([0-9hms. ]+)", body)
    if not match:
        return None
    raw = match.group(1).strip().rstrip(".")
    total = 0.0
    for value, unit in re.findall(r"([0-9]*\.?[0-9]+)\s*([hms])", raw):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total or None


def _quota_reset_hint(body: str) -> str:
    """The reset time, if the API gave one."""
    seconds = _retry_after_seconds(body)
    if seconds is None:
        return "no reset time given"
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"resets in {hours}h{minutes:02d}m"
    if minutes:
        return f"resets in {minutes}m{secs:02d}s"
    return f"resets in {secs}s"


def build_judge_llm(model: str = CHAT_MODEL):
    """A RAGAS LLM that talks to the local LM Studio server.

    This is the *local* judge - the same model that wrote the answers, which
    is exactly why it is not the default any more. ``build_the_judge`` below
    is what the eval scripts use.
    """
    from ragas.cache import DiskCacheBackend

    client = OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)
    return llm_factory(
        model,
        provider="openai",
        client=client,
        # LM Studio implements json_schema, but not json_object or tool
        # calling - the other two modes fail with a 400.
        mode=instructor.Mode.JSON_SCHEMA,
        temperature=0,
        max_tokens=JUDGE_MAX_TOKENS,
        # Without this the judge burns its whole budget on thinking tokens and
        # returns an empty answer. Measured: the same call takes 17s with the
        # trace off and does not finish in 10 minutes with it on.
        reasoning_effort=REASONING_EFFORT or "none",
        cache=DiskCacheBackend(cache_dir=str(judge_cache_dir("local"))),
    )


def build_the_judge(provider: str = JUDGE_PROVIDER):
    """The judge, wherever it lives.

    The judge must not be the model that wrote the answers. The answers come
    from the local Qwen3.5-2B, so the judge is Gemini by default; setting
    ``JUDGE_PROVIDER=local`` goes back to the local model, which is only
    useful for measuring how much the self-judging flattered it.
    """
    if provider == "gemini":
        return build_gemini_judge_llm()
    if provider == "local":
        return build_judge_llm()
    raise ValueError(f"unknown judge provider {provider!r} (use 'gemini' or 'local')")


def judge_cache_dir(provider: str = JUDGE_PROVIDER) -> Path:
    """Each judge gets its own cache, so the two never mix."""
    return JUDGE_CACHE_DIR / provider


# ---------------------------------------------------------------- Gemini judge
GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

# The keywords Gemini's responseSchema does not accept. It takes an OpenAPI
# 3.0 subset, and pydantic adds a few extras on top of that.
_SCHEMA_KEYWORDS_TO_DROP = ("additionalProperties", "title", "default", "$schema")


def _gemini_schema(model: type[BaseModel]) -> dict:
    """A pydantic model as a Gemini ``responseSchema``.

    Gemini wants the schema inlined - it does not follow ``$ref`` - and it
    rejects the pydantic extras listed above.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return resolve(definitions[name])
            return {
                key: resolve(value)
                for key, value in node.items()
                if key not in _SCHEMA_KEYWORDS_TO_DROP
            }
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    resolved = resolve(schema)
    # Gemini requires every property to be listed as required.
    properties = resolved.get("properties", {})
    if properties:
        resolved["required"] = list(properties)
    return resolved


class GeminiJudgeLLM(InstructorBaseRagasLLM):
    """A RAGAS LLM backed by the Gemini API.

    RAGAS hands the model a prompt and a pydantic response model and wants
    the model back. Gemini's ``generateContent`` does exactly that with a
    response schema, so this is a thin wrapper over the REST API: no extra
    dependency, and the structure of the answer is enforced by the API
    rather than by a parser that has to repair whatever came back.

    The judge is deliberately a different model family from the one that
    wrote the answers (see docs/DESIGN.md section 9).
    """

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        api_key: str = GEMINI_API_KEY,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking_budget: int = JUDGE_THINKING_BUDGET,
        cache=None,
    ):
        self.model = model
        self.provider = "google"
        self.api_key = api_key
        self.model_args = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking_budget": thinking_budget,
        }
        self.cache = cache
        # RAGAS checks this and calls `generate` (blocking) or `agenerate`.
        # The async path runs the blocking call in a thread, so several
        # judgements can be in flight at once.
        self.is_async = True

    # ------------------------------------------------------------ caching
    def _cache_key(self, prompt: str, response_model: type[BaseModel]) -> str:
        digest = hashlib.sha256()
        digest.update(self.model.encode("utf-8"))
        digest.update(prompt.encode("utf-8"))
        digest.update(response_model.__name__.encode("utf-8"))
        return digest.hexdigest()

    # ------------------------------------------------------------ the call
    def _payload(self, prompt: str, response_model: type[BaseModel]) -> dict:
        generation_config = {
            "temperature": self.model_args["temperature"],
            "maxOutputTokens": self.model_args["max_tokens"],
            "responseMimeType": "application/json",
            "responseSchema": _gemini_schema(response_model),
        }
        thinking_budget = self.model_args.get("thinking_budget", 0)
        if thinking_budget is not None and thinking_budget >= 0:
            generation_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}
        return {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }

    def generate(self, prompt: str, response_model: t.Type[BaseModel]) -> BaseModel:
        """One structured completion.

        Retries on the failures that are worth retrying: a 429 (rate limit) or
        a 503 (the model is busy) is transient, a 400 is not.

        The one failure that is *not* worth retrying is a 429 that has hit the
        free tier's **daily** cap - the API says how long until it resets,
        which is hours, and retrying for a few minutes only delays the error.
        That one fails immediately, with the reset time in the message, so
        the run says what went wrong instead of grinding to a NaN.
        """
        if self.cache is not None:
            key = self._cache_key(prompt, response_model)
            if self.cache.has_key(key):
                return self.cache.get(key)

        url = f"{GEMINI_API_ROOT}/{self.model}:generateContent"
        payload = self._payload(prompt, response_model)
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        response = None
        for attempt in range(JUDGE_MAX_ATTEMPTS):
            _pace()
            response = requests.post(url, headers=headers, json=payload, timeout=300)
            if response.status_code not in (429, 500, 502, 503, 504):
                break

            body = response.text
            if response.status_code == 429 and _is_daily_quota(body):
                # Hours to wait. Say so plainly rather than burning the
                # retry budget on it.
                raise RuntimeError(
                    "Gemini's free-tier daily quota for this model is exhausted "
                    f"({_quota_reset_hint(body)}). Point JUDGE_MODEL at a model "
                    "with headroom, or wait for the quota to reset."
                )

            # The API tells us how long to wait when it is a rate limit, and
            # its answer is better than any fixed backoff - a per-minute
            # cap says "29s", a per-day one is already handled above.
            wait = _retry_after_seconds(body)
            if wait is None:
                wait = min(60, 2 ** attempt * 5) + (attempt * 3)
            wait = min(wait, 300)
            print(
                f"    Gemini returned {response.status_code}, retrying in {wait:.0f}s",
                flush=True,
            )
            time.sleep(wait)

        if response is None or response.status_code != 200:
            status = response.status_code if response is not None else "no response"
            body = response.text[:400] if response is not None else ""
            raise RuntimeError(f"Gemini returned {status}: {body}")

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {str(data)[:400]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)
        if not text:
            raise RuntimeError(f"Gemini returned an empty answer: {str(data)[:400]}")

        parsed = response_model.model_validate_json(text)
        if self.cache is not None:
            self.cache.set(self._cache_key(prompt, response_model), parsed)
        return parsed

    async def agenerate(
        self, prompt: str, response_model: t.Type[BaseModel]
    ) -> BaseModel:
        """The async entry point RAGAS uses."""
        return await asyncio.to_thread(self.generate, prompt, response_model)


def build_gemini_judge_llm(model: str = JUDGE_MODEL):
    """The Gemini judge, with its verdicts cached on disk."""
    from ragas.cache import DiskCacheBackend

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set - add it to .env, or set JUDGE_PROVIDER=local "
            "to score with the local model instead"
        )
    return GeminiJudgeLLM(
        model=model,
        api_key=GEMINI_API_KEY,
        cache=DiskCacheBackend(cache_dir=str(judge_cache_dir("gemini"))),
    )


# ---------------------------------------------------------------- Gemini embeddings
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


class GeminiEmbeddings:
    """Embeddings from the Gemini API.

    The judge uses these for the two metrics that need vectors (answer
    relevancy, semantic similarity). The local Nomic model would work too, but
    it lives behind the same one-thread LM Studio server that generates the
    answers, and it is the slow part of the eval - a minute per call against
    Gemini's fraction of a second.

    The names are the ones RAGAS's legacy metrics use: ``embed_text`` for the
    semantic similarity metric, ``embed_query`` and ``embed_documents`` for
    answer relevancy.
    """

    def __init__(self, model: str = GEMINI_EMBEDDING_MODEL, api_key: str = GEMINI_API_KEY):
        self.model = model
        self.api_key = api_key

    def _embed(self, text: str) -> list[float]:
        url = f"{GEMINI_API_ROOT}/{self.model}:embedContent"
        response = requests.post(
            url,
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
            },
            timeout=120,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Gemini embeddings returned {response.status_code}: {response.text[:300]}"
            )
        values = response.json().get("embedding", {}).get("values")
        if not values:
            raise RuntimeError(f"Gemini returned no embedding: {response.text[:300]}")
        return values

    def embed_text(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def aembed_text(self, text: str) -> list[float]:
        """The async name RAGAS looks for.

        The semantic similarity metric checks ``hasattr(embeddings,
        "aembed_text")`` and awaits it if it is there; without this method it
        falls back to awaiting the *synchronous* ``embed_text`` and blows up
        with "object list can't be used in 'await' expression".
        """
        return await asyncio.to_thread(self.embed_text, text)


def build_the_embeddings(provider: str = JUDGE_PROVIDER):
    """The embeddings the judge's vector metrics use."""
    if provider == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set - add it to .env")
        return GeminiEmbeddings()
    return build_judge_embeddings()


def build_judge_embeddings(model: str = EMBEDDING_MODEL):
    """An embeddings wrapper over the local Nomic model.

    RAGAS's legacy metrics want an object with ``embed_query`` and
    ``embed_documents`` (answer relevancy) and ``embed_text`` (semantic
    similarity). RAGAS's own modern provider class has none of those - it
    exposes ``embed_text``/``embed_texts`` - so it cannot be passed to them
    directly, which is why this thin adapter exists.

    LM Studio serves ``/v1/embeddings`` directly, so the only thing lost is
    Nomic's task prefix - which matters for the retrieval side (document vs
    query) but not for the judge, where a question and an answer are compared
    with each other. The prefixes are applied anyway, so the judge sees the
    same vector space as the retriever.
    """
    from langchain_openai import OpenAIEmbeddings

    from app.embeddings import DOCUMENT_PREFIX, QUERY_PREFIX

    class _JudgeEmbeddings(OpenAIEmbeddings):
        def __init__(self) -> None:
            super().__init__(
                model=model,
                base_url=OPENAI_BASE_URL,
                api_key=OPENAI_API_KEY,
                check_embedding_ctx_length=False,
                chunk_size=512,
            )

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return super().embed_documents(
                [f"{DOCUMENT_PREFIX}{text}" for text in texts]
            )

        def embed_query(self, text: str) -> list[float]:
            return super().embed_query(f"{QUERY_PREFIX}{text}")

        def embed_text(self, text: str) -> list[float]:
            """The plain, unprefixed embedding (semantic similarity)."""
            return super().embed_query(text)

        async def aembed_text(self, text: str) -> list[float]:
            """RAGAS awaits this name for the semantic similarity metric."""
            return await asyncio.to_thread(self.embed_text, text)

    return _JudgeEmbeddings()


# ---------------------------------------------------------------- references
# A reference answer is what a perfect system would have said. RAGAS needs it
# for context recall and answer similarity.
#
# It is taken from the *expected section* of the corpus, not from whatever the
# retriever happened to return. That is what makes context recall meaningful:
# if retrieval returns the Description when the question asked about the
# containment procedures, recall drops - which is exactly the bug the fast
# path used to have.
_SECTION_ALIASES = {
    "containment": [
        "special containment procedures",
        "containment procedures",
        "temporary containment procedure update",
    ],
    "description": ["description"],
    "object class": ["object class"],
    "addendum": ["addendum"],
    "log": ["log", "recovery"],
    "recovery": ["recovery", "log"],
}


def _find_section(entry: Entry, wanted: list[str]) -> str | None:
    """The text of the first section matching one of `wanted`.

    The match is by name, but not by exact name: the wiki names its
    addenda things like "Addendum A", "Addendum 100-A" and "Addendum
    SCP-999-A", so an exact match on "addendum" never finds them. A section
    whose name *starts with* the wanted name counts, and an exact match
    still wins over a prefix match - otherwise "Description" would beat
    "Description (part 2)".
    """
    exact: str | None = None
    for want in wanted:
        for section in entry.sections:
            name = section.name.lower().strip()
            if name == want:
                return section.text
            if exact is None and name.startswith(want):
                exact = section.text
    return exact


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def build_reference(question: dict, entry: Entry | None) -> str:
    """The reference answer for one eval question.

    An explicit ``reference`` in the eval set always wins. Otherwise the
    answer is taken from the section the question is about, trimmed to the
    sentences that carry the expected keywords - so it is short, and it is
    derived from the corpus rather than from the model's output.

    The object class is a special case: it lives in the entry's *header*
    ("SCP-002 | Object Class: Euclid"), not in any section, so there is no
    section to find. It is recognised by the question asking for the object
    class - by its type, or by the section it expects - rather than by its
    type alone, so that a cross-entry comparison gets a real reference
    instead of a bare word.
    """
    explicit = question.get("reference")
    if explicit:
        return explicit

    if entry is None:
        return ""

    wanted: list[str] = []
    for section in question.get("expect_sections") or []:
        key = section.lower().strip()
        wanted.extend(_SECTION_ALIASES.get(key, [key]))

    asks_for_object_class = question.get("type") == "object_class" or (
        "object class" in wanted
    )
    if asks_for_object_class and entry.object_class:
        return f"The object class of {entry.scp_id} is {entry.object_class}."

    text = _find_section(entry, wanted)
    if not text:
        text = entry.object_class or ""
    if not text:
        return ""

    keywords = [word.lower() for word in (question.get("expect_keywords") or [])]
    if keywords:
        matching = [
            sentence
            for sentence in _sentences(text)
            if any(word in sentence.lower() for word in keywords)
        ]
        if matching:
            return " ".join(matching[:3])
    return " ".join(_sentences(text)[:3])


# ---------------------------------------------------------------- samples
@dataclass
class RagSample:
    """One evaluated question, with everything the metrics need."""

    question: str
    answer: str
    contexts: list[str]
    reference: str
    scp_id: str = ""
    type: str = ""
    path: str = ""
    abstained: bool = False
    sources: list[str] = field(default_factory=list)


# Phrases that mean "the model declined" rather than "the model answered".
ABSTENTION_MARKERS = (
    "i don't know",
    "i do not know",
    "no information",
    "not in the archive",
    "does not contain",
    "no record",
    "not part of series 1",
    "outside of series 1",
    "outside series 1",
    "not covered",
)


def is_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ABSTENTION_MARKERS)


def build_samples(chain, questions: list[dict], on_sample=None) -> list[RagSample]:
    """Run the RAG over the questions and collect the judgeable samples.

    This is the expensive half (one generation per question), so the result is
    cached on disk and reused between runs. ``on_sample`` is called with the
    samples collected so far after every question, so an interrupted run still
    leaves a usable cache behind.

    ``chain.answer`` is used rather than the streaming API because it returns
    the parents it actually put in the prompt. The retrieved contexts have to
    be the ones the model saw - scoring against a different retrieval would
    measure the wrong thing.

    That includes the *label* on each context. The prompt hands the model
    ``[header]\\ntext`` and asks it to cite the label, so the section a block
    came from is part of what the model saw. Scoring the bare text instead
    makes the judge unable to tell an Addendum from a Description - and it
    punishes the model for asserting which section it read, which is a claim
    the header supports and the bare text does not.
    """
    entries = {entry.scp_id: entry for entry in load_entries()}
    samples: list[RagSample] = []

    for index, question in enumerate(questions, start=1):
        started = time.time()
        result = chain.answer(question["q"])
        answer = (result.text or "").strip()
        parents = result.sources

        scp_id = question.get("expect_scp") or ""
        entry = entries.get(scp_id)
        samples.append(
            RagSample(
                question=question["q"],
                answer=answer,
                contexts=[f"[{parent.header}]\n{parent.text}" for parent in parents]
                or [""],
                reference=build_reference(question, entry),
                scp_id=scp_id,
                type=question.get("type", ""),
                path=result.diagnostics.get("path", ""),
                abstained=is_abstention(answer),
                sources=[parent.header for parent in parents],
            )
        )
        print(
            f"  [{index}/{len(questions)}] {question['q'][:60]} "
            f"({len(samples[-1].contexts)} contexts, "
            f"{time.time() - started:.0f}s)",
            flush=True,
        )
        if on_sample is not None:
            on_sample(samples)
    return samples


# ---------------------------------------------------------------- cache
def save_samples(samples: list[RagSample], path: Path) -> None:
    """Write the samples, merging with whatever is already cached.

    Merging is by question, so a later run over a bigger question set reuses
    the answers that were already generated instead of paying for them again.

    The write is atomic: the new file is written next to the old one and
    then renamed over it. A machine that is shut down half way through a
    write therefore leaves the previous cache intact rather than a truncated
    file that no longer parses.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = {sample.question: sample for sample in load_samples(path)}
    for sample in samples:
        merged[sample.question] = sample
    payload = json.dumps([sample.__dict__ for sample in merged.values()], indent=1)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def load_samples(path: Path) -> list[RagSample]:
    """The cached samples.

    If the cache file does not parse, the half-written ``.tmp`` file next to
    it is tried instead - that is the previous good copy of a cache whose
    rename was interrupted.
    """
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        backup = path.with_suffix(path.suffix + ".tmp")
        if not backup.exists():
            return []
        raw = json.loads(backup.read_text(encoding="utf-8"))
    return [RagSample(**item) for item in raw]


def samples_for(samples: list[RagSample], questions: list[dict]) -> list[RagSample]:
    """The cached samples for these questions, in the order they were asked."""
    by_question = {sample.question: sample for sample in samples}
    return [by_question[question["q"]] for question in questions if question["q"] in by_question]


# ---------------------------------------------------------------- metrics
# The metrics that only need the question, the answer and the retrieved
# contexts - no reference answer.
CONTEXT_FREE_METRICS = ("faithfulness", "answer_relevancy")
# The metrics that also need a reference answer.
REFERENCE_METRICS = ("context_precision", "context_recall", "semantic_similarity")


# RAGAS's stock prompts carry a few long worked examples - the context
# precision prompt alone spends ~1200 tokens on three Einstein paragraphs.
# On this box prefill runs at ~1 token/second when several requests share the
# two physical cores, so the examples cost more than the judgement they
# illustrate: the NLI prompt took 19 minutes for one answer, most of it
# prefill and most of the rest the model writing a paragraph of "reason" for
# every statement.
#
# The prompts below say the same thing in a few lines. The scoring maths is
# still RAGAS's - only the wording changes - and the JSON schema still comes
# from the metric, so the output shape is unchanged.
class _ShortReason(BaseModel):
    """A verdict with a reason of a few words rather than a paragraph."""

    reason: str = Field(..., description="a few words at most")


class _ShortNLIAnswer(BaseModel):
    statement: str = Field(..., description="the statement being judged")
    reason: str = Field(..., description="a few words at most")
    verdict: int = Field(..., description="1 if the context supports it, 0 if not")


class _ShortNLIOutput(BaseModel):
    statements: list[_ShortNLIAnswer]


class _ShortRecallItem(BaseModel):
    statement: str = Field(..., description="the statement being judged")
    reason: str = Field(..., description="a few words at most")
    attributed: int = Field(..., description="1 if the context supports it, 0 if not")


class _ShortRecallOutput(BaseModel):
    classifications: list[_ShortRecallItem]


class _ShortVerification(BaseModel):
    reason: str = Field(..., description="a few words at most")
    verdict: int = Field(..., description="1 if useful, 0 if not")


def _short_prompts():
    """The RAGAS prompt classes, with the examples dropped."""
    from ragas.metrics._answer_relevance import ResponseRelevancePrompt
    from ragas.metrics._context_precision import ContextPrecisionPrompt
    from ragas.metrics._context_recall import ContextRecallClassificationPrompt
    from ragas.metrics._faithfulness import (
        NLIStatementPrompt,
        StatementGeneratorPrompt,
    )

    class StatementGenerator(StatementGeneratorPrompt):
        instruction = (
            "Split the answer into standalone factual statements, one claim "
            "per statement. Use no pronouns."
        )
        examples = []

    class NLIStatement(NLIStatementPrompt):
        instruction = (
            "For each statement, decide whether the context supports it. "
            "verdict 1 if the context supports the statement, 0 if it does "
            "not. Keep each reason to a few words."
        )
        examples = []
        output_model = _ShortNLIOutput

    class ResponseRelevance(ResponseRelevancePrompt):
        instruction = (
            "Generate the question that this answer is answering, and say "
            "whether the answer is noncommittal. noncommittal 1 if it "
            "evades the question (for example \"I don't know\"), 0 if it "
            "commits to an answer."
        )
        examples = []

    class ContextPrecision(ContextPrecisionPrompt):
        instruction = (
            "Given the question, the answer and one retrieved context, say "
            "whether that context was useful in arriving at the answer. "
            "verdict 1 if it was, 0 if it was not."
        )
        examples = []
        output_model = _ShortVerification

    class ContextRecall(ContextRecallClassificationPrompt):
        instruction = (
            "For each sentence of the answer, say whether the context "
            "supports it. attributed 1 if it does, 0 if it does not. Keep "
            "each reason to a few words."
        )
        examples = []
        output_model = _ShortRecallOutput

    return {
        "statement_generator": StatementGenerator(),
        "nli": NLIStatement(),
        "relevance": ResponseRelevance(),
        "context_precision": ContextPrecision(),
        "context_recall": ContextRecall(),
    }


def build_metrics(llm, embeddings, names: tuple[str, ...]) -> list:
    """The requested metrics, imported lazily so the package stays optional.

    These are the *legacy* metric classes from ``ragas.metrics``, not the
    newer ones in ``ragas.metrics.collections``. In ragas 0.4.4
    ``evaluate()`` rejects the collections metrics outright ("All metrics must
    be initialised metric objects"), because it dispatches on the old
    ``Metric`` base class. The collections classes are the newer API and are
    only reachable through the ``@experiment`` decorator.

    Each metric takes a different set of inputs, so they cannot all be called
    the same way:

    * ``faithfulness`` - user_input, response, retrieved_contexts
    * ``answer_relevancy`` - user_input, response
    * ``context_precision`` - user_input, retrieved_contexts, **reference**
    * ``context_recall`` - user_input, retrieved_contexts, **reference**
    * ``semantic_similarity`` - reference, response

    ``evaluate()`` sorts that out itself; this only picks which metrics are in
    a given pass.
    """
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
        SemanticSimilarity,
    )

    prompts = _short_prompts()
    available = {
        "faithfulness": lambda: Faithfulness(
            llm=llm,
            statement_generator_prompt=prompts["statement_generator"],
            nli_statements_prompt=prompts["nli"],
        ),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
            strictness=JUDGE_STRICTNESS,
            question_generation=prompts["relevance"],
        ),
        "context_precision": lambda: ContextPrecision(
            llm=llm,
            context_precision_prompt=prompts["context_precision"],
        ),
        "context_recall": lambda: ContextRecall(
            llm=llm,
            context_recall_prompt=prompts["context_recall"],
        ),
        "semantic_similarity": lambda: SemanticSimilarity(embeddings=embeddings),
    }
    return [available[name]() for name in names]
