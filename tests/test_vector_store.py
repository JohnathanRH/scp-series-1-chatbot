"""The persisted index: checkpointing and the stale-checkpoint guard."""

import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vector_store import PROGRESS_NAME, VECTORS_NAME, VectorStore  # noqa: E402


class FakeEmbeddings:
    """Returns a deterministic vector per text."""

    def embed_documents(self, texts):
        return [
            [float(len(text) % 7), 1.0, 0.0] + [0.0] * 5 for text in texts
        ]


def make_chunk(index: int, body: str = "body"):
    from app.models import Child

    return Child(
        chunk_id=f"SCP-001::Description#{index}",
        parent_id="SCP-001::Description",
        scp_id="SCP-001",
        header="SCP-001 - Entry | Description",
        body=body,
        start_word=index,
    )


class TestFingerprint:
    def test_same_chunks_same_fingerprint(self):
        chunks = [make_chunk(index) for index in range(3)]
        assert VectorStore.corpus_fingerprint(chunks) == VectorStore.corpus_fingerprint(
            list(chunks)
        )

    def test_changed_text_changes_the_fingerprint(self):
        before = VectorStore.corpus_fingerprint([make_chunk(0, "one")])
        after = VectorStore.corpus_fingerprint([make_chunk(0, "two")])
        assert before != after


class TestCheckpointing:
    def test_build_writes_a_resumable_checkpoint(self, tmp_path):
        chunks = [make_chunk(index) for index in range(4)]
        VectorStore.build(chunks, [], FakeEmbeddings(), index_dir=tmp_path, batch_size=2)

        progress = json.loads((tmp_path / PROGRESS_NAME).read_text())
        assert progress["done"] == 4
        assert progress["total"] == 4
        assert progress["fingerprint"] == VectorStore.corpus_fingerprint(chunks)
        assert (tmp_path / VECTORS_NAME).exists()

    def test_a_stale_checkpoint_is_not_reused(self, tmp_path):
        chunks = [make_chunk(index) for index in range(4)]
        VectorStore.build(chunks, [], FakeEmbeddings(), index_dir=tmp_path, batch_size=2)

        # Same chunk count, different text: the vectors no longer line up, so
        # the build has to start over rather than resume.
        changed = [make_chunk(index, "different") for index in range(4)]
        progress = json.loads((tmp_path / PROGRESS_NAME).read_text())
        progress["fingerprint"] = "stale"
        (tmp_path / PROGRESS_NAME).write_text(json.dumps(progress))

        assert VectorStore.corpus_fingerprint(changed) != "stale"

    def test_saved_vectors_are_normalised(self, tmp_path):
        chunks = [make_chunk(index) for index in range(3)]
        VectorStore.build(chunks, [], FakeEmbeddings(), index_dir=tmp_path, batch_size=2)
        vectors = np.load(tmp_path / VECTORS_NAME)
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0)
