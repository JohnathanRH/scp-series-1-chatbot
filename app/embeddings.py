"""Nomic Embed v1.5 through LM Studio's OpenAI-compatible endpoint.

Nomic was trained with task prefixes and expects them:
  * documents -> "search_document: <text>"
  * queries   -> "search_query: <text>"

LM Studio does NOT add them (measured: raw vs prefixed vectors differ, so no
prefix is being applied server side), so the client has to. See docs/DESIGN.md
section 0.
"""

from typing import Iterable

from langchain_openai import OpenAIEmbeddings

from app.config import EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class NomicEmbeddings(OpenAIEmbeddings):
    """OpenAIEmbeddings that applies Nomic's task prefixes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents(
            [f"{DOCUMENT_PREFIX}{text}" for text in texts]
        )

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"{QUERY_PREFIX}{text}")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await super().aembed_documents(
            [f"{DOCUMENT_PREFIX}{text}" for text in texts]
        )

    async def aembed_query(self, text: str) -> list[float]:
        return await super().aembed_query(f"{QUERY_PREFIX}{text}")


def build_embeddings(model: str = EMBEDDING_MODEL) -> NomicEmbeddings:
    return NomicEmbeddings(
        model=model,
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
        # Local embedding servers expect text rather than OpenAI token IDs.
        check_embedding_ctx_length=False,
        chunk_size=512,
    )


def embed_documents(texts: Iterable[str]) -> list[list[float]]:
    """Convenience helper for one-off embedding."""
    embeddings = build_embeddings()
    return embeddings.embed_documents(list(texts))
