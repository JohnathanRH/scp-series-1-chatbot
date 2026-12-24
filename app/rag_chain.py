"""Retrieval -> prompt -> generation.

The generation model is a reasoning model: it emits a thinking trace before the
answer. That trace is surfaced as a separate stream so the CLI can show it as
progress instead of leaving the user staring at a blank screen for minutes.

See docs/DESIGN.md section 5.
"""

from dataclasses import dataclass
from typing import Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import (
    CHAT_MODEL,
    MAX_TOKENS,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    REASONING_EFFORT,
    TEMPERATURE,
    TOP_PARENTS,
)
from app.retrieval import HybridRetriever, RetrievedParent

SYSTEM_PROMPT = """You are the SCP Foundation archive assistant.

Rules:
1. Answer ONLY using the provided context. Never use outside knowledge.
2. Every claim must cite the label of the context block it came from, copied
   exactly, e.g. [SCP-002 - The "Living" Room | Description].
3. If the context does not contain the answer, reply exactly: I don't know.
4. The archive covers SCP Series 1 only (SCP-001 to SCP-999). If the question is
   about another series, or about something unrelated to the archive, say so.
5. Be brief: at most 3 sentences, no preamble, no restating the question."""


@dataclass
class Answer:
    text: str
    thinking: str
    sources: list[RetrievedParent]
    diagnostics: dict


class RagChain:
    def __init__(
        self,
        retriever: HybridRetriever,
        top_parents: int = TOP_PARENTS,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ):
        self.retriever = retriever
        self.top_parents = top_parents
        self.llm = ChatOpenAI(
            model=CHAT_MODEL,
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
            # "none" turns off Qwen3.5's thinking trace. It is the difference
            # between a ~1 minute answer and a ~5 minute one.
            reasoning_effort=REASONING_EFFORT or None,
        )
        self._answer_cache: dict[tuple, Answer] = {}

    # ------------------------------------------------------------- prompt
    @staticmethod
    def build_context(parents: list[RetrievedParent]) -> str:
        """Label each block with its header, so the model can cite it."""
        blocks = []
        for item in parents:
            blocks.append(f"[{item.header}]\n{item.text}")
        return "\n\n".join(blocks)

    def build_messages(self, question: str, parents: list[RetrievedParent]):
        context = self.build_context(parents)
        human = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above, citing [SCP-xxx - Title | Section]."
        )
        return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]

    # ------------------------------------------------------------- answer
    def stream(self, question: str) -> Iterator[tuple[str, str]]:
        """Yield ('thinking'|'answer'|'sources', text) chunks."""
        parents, diagnostics = self.retriever.retrieve(question, self.top_parents)
        if not parents:
            yield "answer", "I don't know."
            return

        cache_key = (question, tuple(item.parent.parent_id for item in parents))
        cached = self._answer_cache.get(cache_key)
        if cached is not None:
            if cached.thinking:
                yield "thinking", cached.thinking
            if cached.text:
                yield "answer", cached.text
            yield "sources", [item.header for item in cached.sources]
            return

        produced_answer = False
        answer_parts: list[str] = []
        thinking_parts: list[str] = []
        for chunk in self.llm.stream(self.build_messages(question, parents)):
            reasoning = chunk.additional_kwargs.get("reasoning_content") or ""
            if reasoning:
                thinking_parts.append(reasoning)
                yield "thinking", reasoning
            if chunk.content:
                produced_answer = True
                answer_parts.append(chunk.content)
                yield "answer", chunk.content

        if not produced_answer:
            # The model burned its whole token budget on reasoning and never
            # emitted an answer. Say so instead of printing nothing.
            message = "\n[no answer produced - the model ran out of tokens]"
            answer_parts.append(message)
            yield "answer", message

        self._answer_cache[cache_key] = Answer(
            text="".join(answer_parts),
            thinking="".join(thinking_parts),
            sources=parents,
            diagnostics=diagnostics,
        )
        yield "sources", [item.header for item in parents]

    def answer(self, question: str) -> Answer:
        """Non-streaming answer (used by the eval harness)."""
        parents, diagnostics = self.retriever.retrieve(question, self.top_parents)
        cache_key = (question, tuple(item.parent.parent_id for item in parents))
        if cache_key in self._answer_cache:
            return self._answer_cache[cache_key]

        if not parents:
            result = Answer("", "", [], diagnostics)
            self._answer_cache[cache_key] = result
            return result

        message = self.llm.invoke(self.build_messages(question, parents))
        reasoning = message.additional_kwargs.get("reasoning_content") or ""
        result = Answer(message.content or "", reasoning, parents, diagnostics)
        self._answer_cache[cache_key] = result
        return result
