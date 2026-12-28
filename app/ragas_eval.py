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

JUDGE_MAX_TOKENS = 1024

JUDGE_STRICTNESS = 1

JUDGE_CACHE_DIR = EVAL_DIR / "ragas_cache"

JUDGE_TIMEOUT = 3600

JUDGE_MAX_ATTEMPTS = 8

_DAILY_QUOTA_MARKERS = ("per day", "requests per day", "perday")

JUDGE_MIN_INTERVAL = config.JUDGE_MIN_INTERVAL

_PACE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def _pace() -> None:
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
    lowered = body.lower()
    if not any(marker in lowered for marker in _DAILY_QUOTA_MARKERS):
        return False
    return "quota" in lowered


def _retry_after_seconds(body: str) -> float | None:
    match = re.search(r"retry in ([0-9hms. ]+)", body)
    if not match:
        return None
    raw = match.group(1).strip().rstrip(".")
    total = 0.0
    for value, unit in re.findall(r"([0-9]*\.?[0-9]+)\s*([hms])", raw):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total or None


def _quota_reset_hint(body: str) -> str:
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
    from ragas.cache import DiskCacheBackend

    client = OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)
    return llm_factory(
        model,
        provider="openai",
        client=client,
        mode=instructor.Mode.JSON_SCHEMA,
        temperature=0,
        max_tokens=JUDGE_MAX_TOKENS,
        reasoning_effort=REASONING_EFFORT or "none",
        cache=DiskCacheBackend(cache_dir=str(judge_cache_dir("local"))),
    )


def build_the_judge(provider: str = JUDGE_PROVIDER):
    if provider == "gemini":
        return build_gemini_judge_llm()
    if provider == "local":
        return build_judge_llm()
    raise ValueError(f"unknown judge provider {provider!r} (use 'gemini' or 'local')")


def judge_cache_dir(provider: str = JUDGE_PROVIDER) -> Path:
    return JUDGE_CACHE_DIR / provider


GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

_SCHEMA_KEYWORDS_TO_DROP = ("additionalProperties", "title", "default", "$schema")


def _gemini_schema(model: type[BaseModel]) -> dict:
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
    properties = resolved.get("properties", {})
    if properties:
        resolved["required"] = list(properties)
    return resolved


class GeminiJudgeLLM(InstructorBaseRagasLLM):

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
        self.is_async = True

    def _cache_key(self, prompt: str, response_model: type[BaseModel]) -> str:
        digest = hashlib.sha256()
        digest.update(self.model.encode("utf-8"))
        digest.update(prompt.encode("utf-8"))
        digest.update(response_model.__name__.encode("utf-8"))
        return digest.hexdigest()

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
                raise RuntimeError(
                    "Gemini's free-tier daily quota for this model is exhausted "
                    f"({_quota_reset_hint(body)}). Point JUDGE_MODEL at a model "
                    "with headroom, or wait for the quota to reset."
                )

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
        return await asyncio.to_thread(self.generate, prompt, response_model)


def build_gemini_judge_llm(model: str = JUDGE_MODEL):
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


GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


class GeminiEmbeddings:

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
        return await asyncio.to_thread(self.embed_text, text)


def build_the_embeddings(provider: str = JUDGE_PROVIDER):
    if provider == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set - add it to .env")
        return GeminiEmbeddings()
    return build_judge_embeddings()


def build_judge_embeddings(model: str = EMBEDDING_MODEL):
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
            return super().embed_query(text)

        async def aembed_text(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return _JudgeEmbeddings()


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


@dataclass
class RagSample:

    question: str
    answer: str
    contexts: list[str]
    reference: str
    scp_id: str = ""
    type: str = ""
    path: str = ""
    abstained: bool = False
    sources: list[str] = field(default_factory=list)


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


def save_samples(samples: list[RagSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = {sample.question: sample for sample in load_samples(path)}
    for sample in samples:
        merged[sample.question] = sample
    payload = json.dumps([sample.__dict__ for sample in merged.values()], indent=1)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def load_samples(path: Path) -> list[RagSample]:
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
    by_question = {sample.question: sample for sample in samples}
    return [by_question[question["q"]] for question in questions if question["q"] in by_question]


CONTEXT_FREE_METRICS = ("faithfulness", "answer_relevancy")
REFERENCE_METRICS = ("context_precision", "context_recall", "semantic_similarity")


class _ShortReason(BaseModel):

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
