"""The persisted index: a FAISS vector index, a BM25 index and the chunks.

Layout in data/index/:
    vectors.npy        float32 [n_chunks, dim], L2-normalised
    faiss.index        IndexFlatIP over those vectors (== cosine)
    chunks.pkl         the child chunks, in vector order
    parents.pkl        the parent sections, keyed by parent_id
    bm25.pkl           the BM25Okapi index over the child chunks
    meta.json          counts, config and build metadata
"""

import hashlib
import json
import pickle
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import INDEX_DIR
from app.models import Child, Parent
from app.tokenizer import tokenize

VECTORS_NAME = "vectors.npy"
FAISS_NAME = "faiss.index"
CHUNKS_NAME = "chunks.pkl"
PARENTS_NAME = "parents.pkl"
BM25_NAME = "bm25.pkl"
META_NAME = "meta.json"
PROGRESS_NAME = "embed_progress.json"


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _embed_with_retry(
    embeddings,
    texts: list[str],
    attempts: int = 10,
    max_wait: int = 60,
) -> list[list[float]]:
    """Embed a batch, retrying if the local server hiccups.

    A multi-hour build should not die because the embedding server was
    restarted underneath it, so this waits out roughly ten minutes of
    downtime before giving up. The checkpoint means a crash is recoverable,
    but a retry is cheaper.
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return embeddings.embed_documents(texts)
        except Exception as error:  # network hiccup / server restart
            last_error = error
            if attempt == attempts - 1:
                break
            wait = min(max_wait, 2**attempt)
            print(
                f"  embedding failed ({error}) - retrying in {wait}s "
                f"({attempt + 1}/{attempts})",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"embedding failed after {attempts} attempts: {last_error}")


class VectorStore:
    """Holds both indexes plus the chunk/parent payloads."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[Child],
        parents: list[Parent],
        bm25: BM25Okapi,
        meta: dict | None = None,
        bm25_corpus: list[list[str]] | None = None,
    ):
        self.index = index
        self.chunks = chunks
        self.parents = parents
        self.bm25 = bm25
        self.bm25_corpus = bm25_corpus or []
        self.meta = meta or {}
        self.parents_by_id = {parent.parent_id: parent for parent in parents}
        self.chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.entries_by_scp: dict[str, list[Parent]] = {}
        for parent in parents:
            self.entries_by_scp.setdefault(parent.scp_id, []).append(parent)

    # ------------------------------------------------------------ building
    @staticmethod
    def corpus_fingerprint(chunks: list[Child]) -> str:
        """A hash of the exact text that is being embedded.

        The resume logic below assumes the chunk list is unchanged - if the
        corpus was re-parsed the vectors no longer line up with the chunks,
        so the fingerprint is what makes a stale checkpoint detectable.
        """
        digest = hashlib.sha256()
        for chunk in chunks:
            digest.update(chunk.chunk_id.encode("utf-8", "ignore"))
            digest.update(b"\x00")
            digest.update(chunk.embed_text.encode("utf-8", "ignore"))
            digest.update(b"\x01")
        return digest.hexdigest()

    @staticmethod
    def embed_chunks(
        chunks: list[Child],
        embeddings,
        index_dir: Path = INDEX_DIR,
        batch_size: int = 16,
        resume: bool = True,
    ) -> np.ndarray:
        """Embed every chunk, checkpointing so a 3.5 hour build can resume."""
        index_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = index_dir / VECTORS_NAME
        progress_path = index_dir / PROGRESS_NAME

        total = len(chunks)
        fingerprint = VectorStore.corpus_fingerprint(chunks)
        start = 0
        if resume and vectors_path.exists() and progress_path.exists():
            progress = json.loads(progress_path.read_text())
            if progress.get("total") == total and progress.get("fingerprint") == fingerprint:
                start = int(progress.get("done", 0))
                print(f"resuming embedding at {start}/{total}")
            elif progress.get("fingerprint") != fingerprint:
                print("checkpoint is from a different corpus - embedding from scratch")

        if start == 0:
            probe = embeddings.embed_documents([chunks[0].embed_text]) if chunks else []
            dim = len(probe[0]) if probe else 768
            vectors = np.lib.format.open_memmap(
                vectors_path, mode="w+", dtype=np.float32, shape=(total, dim)
            )
        else:
            vectors = np.lib.format.open_memmap(vectors_path, mode="r+")

        for index in range(start, total, batch_size):
            batch = chunks[index : index + batch_size]
            embedded = _embed_with_retry(
                embeddings, [chunk.embed_text for chunk in batch]
            )
            vectors[index : index + len(batch)] = np.asarray(
                embedded, dtype=np.float32
            )
            vectors.flush()
            done = min(index + len(batch), total)
            progress_path.write_text(
                json.dumps(
                    {"done": done, "total": total, "fingerprint": fingerprint}
                ),
                encoding="utf-8",
            )
            if done % (batch_size * 10) == 0 or done == total:
                print(f"  embedded {done}/{total} chunks", flush=True)

        return np.asarray(vectors)

    @classmethod
    def build(
        cls,
        chunks: list[Child],
        parents: list[Parent],
        embeddings,
        index_dir: Path = INDEX_DIR,
        batch_size: int = 16,
        resume: bool = True,
    ) -> "VectorStore":
        index_dir.mkdir(parents=True, exist_ok=True)
        vectors = cls.embed_chunks(
            chunks, embeddings, index_dir=index_dir, batch_size=batch_size, resume=resume
        )
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        # Persist the normalised vectors, so vectors.npy matches the index.
        np.save(index_dir / VECTORS_NAME, vectors)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(index_dir / FAISS_NAME))

        corpus = [tokenize(chunk.embed_text) for chunk in chunks]
        bm25 = BM25Okapi(corpus)

        (index_dir / CHUNKS_NAME).write_bytes(pickle.dumps(chunks))
        (index_dir / PARENTS_NAME).write_bytes(pickle.dumps(parents))
        (index_dir / BM25_NAME).write_bytes(
            pickle.dumps({"bm25": bm25, "corpus": corpus})
        )
        meta = {
            "chunks": len(chunks),
            "parents": len(parents),
            "dim": int(vectors.shape[1]),
            "scp_entries": len({parent.scp_id for parent in parents}),
        }
        (index_dir / META_NAME).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"index built: {meta}")
        return cls(index, chunks, parents, bm25, meta, bm25_corpus=corpus)

    # --------------------------------------------------------------- io
    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "VectorStore":
        index = faiss.read_index(str(index_dir / FAISS_NAME))
        chunks = pickle.loads((index_dir / CHUNKS_NAME).read_bytes())
        parents = pickle.loads((index_dir / PARENTS_NAME).read_bytes())
        payload = pickle.loads((index_dir / BM25_NAME).read_bytes())
        if isinstance(payload, dict):
            bm25, corpus = payload["bm25"], payload.get("corpus", [])
        else:  # older single-object format
            bm25, corpus = payload, []
        meta_path = index_dir / META_NAME
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(index, chunks, parents, bm25, meta, bm25_corpus=corpus)

    @classmethod
    def exists(cls, index_dir: Path = INDEX_DIR) -> bool:
        return (index_dir / FAISS_NAME).exists() and (index_dir / BM25_NAME).exists()

    # ----------------------------------------------------------- search
    def search_vector(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-k by cosine similarity (the index is inner product over
        normalised vectors)."""
        vector = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        vector = vector / (np.linalg.norm(vector) or 1.0)
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [
            (int(index), float(score))
            for index, score in zip(ids[0], scores[0])
            if index != -1
        ]

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:k]
        return [
            (int(index), float(scores[index]))
            for index in order
            if scores[index] > 0
        ]

    def parents_for_scp(self, scp_id: str) -> list[Parent]:
        return self.entries_by_scp.get(scp_id, [])
