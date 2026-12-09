"""Regression tests for the two ways a re-ingest can lose a source.

Re-ingesting a file that shrank used to leave its old higher-index chunks behind,
because upsert only overwrites ids it is given. Clearing the source first fixed
that and introduced the opposite failure (SB-F-65): the delete was committed
before anything replaced it, so an embed or an upsert that raised in between
left the source with nothing. Both must hold at once, and both are tested here:
a re-ingest ends with exactly the new chunks, and a re-ingest that *fails* ends
with exactly the old ones.
"""
import pytest

from secondbrain.fakes import FakeStore
from secondbrain.store import ChromaStore


def _meta(n):
    return [{"source": "a.md", "name": "a.md", "chunk": i} for i in range(n)]


def test_delete_source_removes_every_chunk(tmp_path):
    store = ChromaStore(persist_dir=tmp_path, collection="reingest_test")
    store.upsert(
        ids=["a.md#0", "a.md#1", "a.md#2"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["one", "two", "three"],
        metadatas=_meta(3),
    )
    assert store.count() == 3

    store.delete_source("a.md")
    assert store.count() == 0


def test_reingesting_a_shrunk_file_leaves_no_orphans(tmp_path):
    store = ChromaStore(persist_dir=tmp_path, collection="reingest_test")
    # First ingest: 3 chunks.
    store.upsert(
        ids=["a.md#0", "a.md#1", "a.md#2"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["one", "two", "three"],
        metadatas=_meta(3),
    )
    # Re-ingest after the file shrank to a single chunk.
    store.delete_source("a.md")
    store.upsert(
        ids=["a.md#0"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["only"],
        metadatas=_meta(1),
    )
    assert store.count() == 1  # not 3 — the orphans are gone


def test_ingest_paths_leaves_a_shrunk_file_with_only_its_new_chunks(tmp_path, monkeypatch):
    """The pipeline must not leave a file's prior chunks behind.

    This used to assert the *order* of the calls — delete before upsert — which
    is the order SB-F-65 is about. What it was really protecting is the end
    state, so that is what it asserts now: the store holds the new chunks and
    nothing from the ingest before.
    """
    from secondbrain import ingest

    store = FakeStore()
    monkeypatch.setattr(ingest, "Store", lambda *a, **k: store)
    monkeypatch.setattr(ingest, "embed", lambda texts: [[0.0] for _ in texts])

    note = tmp_path / "note.md"
    note.write_text("".join(f"line {n} hello\n" for n in range(400)))
    long_run = sum(n for _, n in ingest.ingest_paths(note))
    assert long_run >= 2 and store.count() == long_run

    note.write_text("one short line\n")
    short_run = sum(n for _, n in ingest.ingest_paths(note))

    assert short_run == 1
    assert store.count() == 1  # not long_run + 1 — the orphans are gone
    assert [point["document"] for point in store.documents()] == ["one short line"]


class TestAFailedReingestKeepsWhatWasThere:
    """SB-F-65: a re-ingest that cannot finish must not empty the source.

    The delete used to be committed before anything replaced it, so a gateway
    that went down between the two left a note that had answered holding no
    vector points and no keyword rows. Verdict's probe measured (2, 2) -> (0, 0)
    at cbe5319. The invariant is the pair: every chunk of the source, in both
    stores, survives a re-ingest that raises.
    """

    @staticmethod
    def _wire(tmp_path, monkeypatch):
        from secondbrain import ingest
        from secondbrain.keyword_index import KeywordIndex

        store = ChromaStore(persist_dir=tmp_path / "chroma", collection="reingest_test")
        index = KeywordIndex(tmp_path / "keyword-index.sqlite3")
        monkeypatch.setattr(ingest, "Store", lambda *a, **k: store)
        monkeypatch.setattr(ingest, "_index", index)
        monkeypatch.setattr(ingest, "embed", lambda texts: [[1.0, float(i)] for i, _ in enumerate(texts)])
        return ingest, store, index

    @staticmethod
    def _held(store, index) -> tuple[int, int]:
        return store.count(), index.count("reingest_test")

    @staticmethod
    def _body(word: str) -> str:
        """Distinct lines: chunk ids are content-addressed, so repeated text collides."""
        return "".join(f"line {n} {word}\n" for n in range(400))

    def test_a_failed_embed_leaves_a_file_s_previous_ingest_in_place(self, tmp_path, monkeypatch):
        ingest, store, index = self._wire(tmp_path, monkeypatch)
        note = tmp_path / "note.md"
        note.write_text(self._body("hello"))
        assert list(ingest.ingest_paths(note))
        before = self._held(store, index)
        assert before[0] >= 2 and before[1] >= 2

        def gateway_is_down(texts):
            raise RuntimeError("gateway 502 (stub)")

        monkeypatch.setattr(ingest, "embed", gateway_is_down)
        note.write_text(self._body("edited"))
        with pytest.raises(RuntimeError, match="gateway 502"):
            list(ingest.ingest_paths(note))

        assert self._held(store, index) == before

    def test_a_failed_embed_leaves_ingest_text_s_previous_copy_in_place(self, tmp_path, monkeypatch):
        ingest, store, index = self._wire(tmp_path, monkeypatch)
        assert ingest.ingest_text(self._body("hello"), source="claim1b")
        before = self._held(store, index)
        assert before[0] >= 2 and before[1] >= 2

        def gateway_is_down(texts):
            raise RuntimeError("gateway 502 (stub)")

        monkeypatch.setattr(ingest, "embed", gateway_is_down)
        with pytest.raises(RuntimeError, match="gateway 502"):
            ingest.ingest_text(self._body("edited"), source="claim1b")

        assert self._held(store, index) == before

    def test_a_failed_vector_upsert_leaves_the_keyword_rows_in_place(self, tmp_path, monkeypatch):
        """The other half of the title: an upsert failure must not empty it either."""
        ingest, store, index = self._wire(tmp_path, monkeypatch)
        note = tmp_path / "note.md"
        note.write_text(self._body("hello"))
        assert list(ingest.ingest_paths(note))
        before = self._held(store, index)

        def disk_is_full(**kwargs):
            raise OSError("no space left on device (stub)")

        monkeypatch.setattr(store, "upsert", disk_is_full)
        note.write_text(self._body("edited"))
        with pytest.raises(OSError, match="no space left"):
            list(ingest.ingest_paths(note))

        points, rows = self._held(store, index)
        assert points == before[0]
        assert rows >= before[1]
