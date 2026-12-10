from __future__ import annotations

from typer.testing import CliRunner

from secondbrain.fakes import FakeStoreFactory


def test_ask_routes_to_named_collection(monkeypatch):
    import secondbrain.ask as ask_module

    make_store = FakeStoreFactory()

    monkeypatch.setattr(ask_module, "Store", make_store)

    out = ask_module.ask("what is stored?", collection="second_brain_public")
    captured = {"collection": make_store.collections[-1]}

    assert captured["collection"] == "second_brain_public"
    assert out["sources"] == []


def test_recall_routes_to_named_collection(monkeypatch, tmp_path):
    import secondbrain.ask as ask_module
    from secondbrain import hybrid
    from secondbrain.keyword_index import KeywordIndex

    make_store = FakeStoreFactory(
        count=1,
        hits=[
            {
                "document": "chunk text",
                "metadata": {"source": "source.md"},
                "distance": 0.12345,
            }
        ],
    )

    monkeypatch.setattr(ask_module, "Store", make_store)
    monkeypatch.setattr(ask_module, "embed", lambda texts: [[0.5, 0.6]])
    monkeypatch.setattr(hybrid, "_index", KeywordIndex(tmp_path / "keyword-index.sqlite3"))

    out = ask_module.recall("query", top_k=3, collection="second_brain_neutral")
    store = make_store.stores["second_brain_neutral"]
    _, qvec, limit = [call for call in store.calls if call[0] == "query"][-1]
    captured = {"collection": make_store.collections[-1], "qvec": qvec, "limit": limit}

    assert captured == {"collection": "second_brain_neutral", "qvec": [0.5, 0.6], "limit": 3}
    assert out == {
        "count": 1,
        "hits": [{"source": "source.md", "distance": 0.1235, "text": "chunk text"}],
    }


def test_ingest_paths_routes_to_named_collection(tmp_path, monkeypatch):
    from secondbrain import ingest

    make_store = FakeStoreFactory()

    monkeypatch.setattr(ingest, "Store", make_store)
    monkeypatch.setattr(ingest, "embed", lambda texts: [[0.0] for _ in texts])

    note = tmp_path / "note.md"
    note.write_text("hello world\n" * 40)

    out = list(ingest.ingest_paths(note, collection="second_brain_public"))
    store = make_store.stores["second_brain_public"]
    _, ids, *_ = [call for call in store.calls if call[0] == "upsert"][-1]
    # The sweep that replaces an earlier ingest of this file, which since
    # SB-F-65 runs after the write and keeps the ids the write just produced.
    _, swept, kept = [call for call in store.calls if call[0] == "delete_source_except"][-1]
    captured = {"collection": make_store.collections[-1], "swept": swept, "upserted": len(ids)}

    assert captured == {"collection": "second_brain_public", "swept": str(note), "upserted": 1}
    assert kept == list(ids)
    assert out == [(note, 1)]


def test_learn_routes_to_named_collection(tmp_path, monkeypatch):
    from secondbrain import memory

    captured = {}
    path = tmp_path / "memory.md"

    monkeypatch.setattr(memory, "write_memory", lambda text, source="user", collection=None: path)

    def fake_ingest_paths(ingest_path, collection=None):
        captured["path"] = ingest_path
        captured["collection"] = collection
        yield ingest_path, 2

    monkeypatch.setattr(memory, "ingest_paths", fake_ingest_paths)

    out = memory.learn("remember this", collection="second_brain_public")

    assert captured == {"path": path, "collection": "second_brain_public"}
    assert out == {"path": path, "chunks": 2}


def test_cli_global_collection_flows_to_recall(monkeypatch):
    from secondbrain import cli

    captured = {}
    monkeypatch.setattr(
        cli,
        "recall_fn",
        lambda query, top_k=0, collection=None: captured.update(
            query=query, top_k=top_k, collection=collection
        )
        or {"count": 0, "hits": []},
    )

    result = CliRunner().invoke(cli.app, ["--collection", "second_brain_public", "recall", "hybrid", "--k", "4"])

    assert result.exit_code == 0
    assert captured == {"query": "hybrid", "top_k": 4, "collection": "second_brain_public"}
