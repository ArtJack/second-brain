"""Vector store adapters.

Chroma remains the zero-infra default. Qdrant is available when `SB_STORE=qdrant`,
which lets the same CLI use the hosted vector DB already running in the AI lab.
Embeddings are always passed explicitly, so neither store downloads its own model.
"""
from __future__ import annotations

import uuid
import warnings
from pathlib import Path
from typing import Any, Protocol

import chromadb

from .config import cfg


class VectorStore(Protocol):
    """What the callers of a store use, and all they may use.

    A hit is a dict with `document`, `metadata` and `distance`. ChromaStore and
    QdrantStore both satisfy it, and `Store()` returns one of them.
    """

    @property
    def collection_name(self) -> str: ...

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Write chunks; an id that is already stored is replaced, not duplicated."""
        ...

    def delete_source(self, source: str) -> None:
        """Drop every chunk whose metadata `source` equals `source`."""
        ...

    def delete_source_except(self, source: str, keep_ids: list[str]) -> None:
        """Drop every chunk of `source` except the ids in `keep_ids`.

        This is how a re-ingest sweeps up what the new copy replaced. Deleting
        the whole source first and writing afterwards is the shape that lost it
        (SB-F-65): the delete committed, the write raised, and a note that had
        answered held nothing. Writing first and sweeping after cannot empty a
        source, because the sweep only ever removes what the write did not
        produce. An empty `keep_ids` is a full delete.
        """
        ...

    def query(self, embedding: list[float], k: int) -> list[dict[str, Any]]:
        """The stored chunks nearest `embedding`, at most `k` of them."""
        ...

    def documents(self) -> list[dict[str, Any]]:
        """Every stored chunk, each with distance 1.0."""
        ...

    def get_source_chunk(self, source: str, chunk: int) -> dict[str, Any] | None:
        """The chunk numbered `chunk` of `source`, with distance 1.0, or None."""
        ...

    def sources(self) -> dict[str, int]:
        """Every distinct metadata `source`, with its chunk count."""
        ...

    def count(self) -> int: ...

    def reset(self) -> None:
        """Empty the collection this store was opened on."""
        ...


class ChromaStore:
    def __init__(self, persist_dir: Path | None = None, collection: str | None = None) -> None:
        path = persist_dir or cfg.persist_dir
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection(
            name=collection or cfg.collection,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection_name(self) -> str:
        return self._col.name

    def upsert(self, ids, embeddings, documents, metadatas) -> None:
        self._col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def delete_source(self, source: str) -> None:
        """Drop every chunk previously ingested from `source` (matched on metadata)."""
        self._col.delete(where={"source": source})

    def delete_source_except(self, source: str, keep_ids: list[str]) -> None:
        """Drop this source's chunks other than `keep_ids`, which were just written."""
        if not keep_ids:
            self.delete_source(source)
            return
        keep = set(keep_ids)
        # `include=[]` asks for ids and nothing else: the documents and vectors
        # of a whole source are exactly what this call does not need.
        stale = [point_id for point_id in self._col.get(where={"source": source}, include=[])["ids"] if point_id not in keep]
        if stale:
            self._col.delete(ids=stale)

    def query(self, embedding: list[float], k: int):
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        # Flatten Chroma's per-query nesting into a simple list of hits.
        hits = []
        # strict: these are parallel arrays from one query. Different lengths
        # would mean the store disagreed with itself, and zip's default is to
        # quietly return the shorter answer.
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            hits.append({"document": doc, "metadata": meta, "distance": dist})
        return hits

    def documents(self, batch_size: int = 500):
        """Return all stored documents for lightweight local keyword search."""
        hits = []
        total = self.count()
        for offset in range(0, total, batch_size):
            res = self._col.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            for doc, meta in zip(res.get("documents") or [], res.get("metadatas") or [], strict=True):
                hits.append({"document": doc or "", "metadata": meta or {}, "distance": 1.0})
        return hits

    def get_source_chunk(self, source: str, chunk: int):
        res = self._col.get(
            where={"$and": [{"source": source}, {"chunk": chunk}]},
            limit=1,
            include=["documents", "metadatas"],
        )
        docs = res.get("documents") or []
        metadatas = res.get("metadatas") or []
        if not docs:
            return None
        return {"document": docs[0] or "", "metadata": metadatas[0] or {}, "distance": 1.0}

    def sources(self, batch_size: int = 1000) -> dict[str, int]:
        """Every distinct `source` in the collection, with its chunk count."""
        counts: dict[str, int] = {}
        total = self.count()
        for offset in range(0, total, batch_size):
            res = self._col.get(limit=batch_size, offset=offset, include=["metadatas"])
            for meta in res.get("metadatas") or []:
                source = (meta or {}).get("source")
                if source:
                    counts[source] = counts.get(source, 0) + 1
        return counts

    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        # Rebuild the collection this store was opened on, not the configured
        # default. Reading cfg.collection here meant `sb --collection scratch
        # ingest --reset` wiped `scratch` and then pointed the handle at the
        # owner's real brain, so every upsert for the rest of that run landed
        # there. QdrantStore.reset never had the bug; Chroma is the default.
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )


class QdrantStore:
    def __init__(self, collection: str | None = None) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
        except ImportError as exc:
            raise RuntimeError(
                "Qdrant backend requires qdrant-client. Run `uv sync` after updating dependencies."
            ) from exc

        self._models = models
        self._collection = collection or cfg.collection
        if cfg.qdrant_url == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Api key is used with an insecure connection.")
                self._client = QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key)

    @property
    def collection_name(self) -> str:
        return self._collection

    @staticmethod
    def _point_id(source_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, source_id))

    def _exists(self) -> bool:
        try:
            return bool(self._client.collection_exists(collection_name=self._collection))
        except Exception as exc:
            if "401" in str(exc) or "Unauthorized" in str(exc):
                raise RuntimeError(
                    "Qdrant rejected the request. Set QDRANT_API_KEY in .env "
                    "or switch back to SB_STORE=chroma."
                ) from exc
            raise

    def _ensure_collection(self, vector_size: int) -> None:
        if self._exists():
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=self._models.VectorParams(
                size=vector_size,
                distance=self._models.Distance.COSINE,
            ),
        )

    def upsert(self, ids, embeddings, documents, metadatas) -> None:
        if not embeddings:
            return
        self._ensure_collection(len(embeddings[0]))
        points = []
        for source_id, vector, document, metadata in zip(ids, embeddings, documents, metadatas, strict=True):
            payload = dict(metadata)
            payload["source_id"] = source_id
            payload["document"] = document
            points.append(
                self._models.PointStruct(
                    id=self._point_id(source_id),
                    vector=vector,
                    payload=payload,
                )
            )
        self._client.upsert(collection_name=self._collection, points=points)

    def delete_source(self, source: str) -> None:
        """Drop every point previously ingested from `source` (matched on payload)."""
        if not self._exists():
            return
        self._client.delete(
            collection_name=self._collection,
            points_selector=self._models.FilterSelector(
                filter=self._models.Filter(
                    must=[
                        self._models.FieldCondition(
                            key="source",
                            match=self._models.MatchValue(value=source),
                        )
                    ]
                )
            ),
        )

    def delete_source_except(self, source: str, keep_ids: list[str]) -> None:
        """Drop this source's points other than `keep_ids`, which were just written."""
        if not self._exists():
            return
        if not keep_ids:
            self.delete_source(source)
            return
        self._client.delete(
            collection_name=self._collection,
            points_selector=self._models.FilterSelector(
                filter=self._models.Filter(
                    must=[
                        self._models.FieldCondition(
                            key="source",
                            match=self._models.MatchValue(value=source),
                        )
                    ],
                    # By point id rather than by the `source_id` payload: the id
                    # is derived from it, needs no payload index, and is what
                    # upsert just wrote.
                    must_not=[
                        self._models.HasIdCondition(
                            has_id=[self._point_id(keep) for keep in keep_ids]
                        )
                    ],
                )
            ),
        )

    def query(self, embedding: list[float], k: int):
        if not self._exists():
            return []
        response = self._client.query_points(
            collection_name=self._collection,
            query=embedding,
            limit=k,
            with_payload=True,
        )
        results = []
        for hit in response.points:
            payload = hit.payload or {}
            metadata = {key: value for key, value in payload.items() if key != "document"}
            results.append(
                {
                    "document": payload.get("document", ""),
                    "metadata": metadata,
                    "distance": 1 - float(hit.score),
                }
            )
        return results

    def documents(self, batch_size: int = 500):
        """Return all stored documents for lightweight local keyword search."""
        if not self._exists():
            return []
        results = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                metadata = {key: value for key, value in payload.items() if key != "document"}
                results.append(
                    {
                        "document": payload.get("document", ""),
                        "metadata": metadata,
                        "distance": 1.0,
                    }
                )
            if offset is None:
                break
        return results

    def get_source_chunk(self, source: str, chunk: int):
        if not self._exists():
            return None
        response, _ = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=self._models.Filter(
                must=[
                    self._models.FieldCondition(
                        key="source",
                        match=self._models.MatchValue(value=source),
                    ),
                    self._models.FieldCondition(
                        key="chunk",
                        match=self._models.MatchValue(value=chunk),
                    ),
                ]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        if not response:
            return None
        payload = response[0].payload or {}
        metadata = {key: value for key, value in payload.items() if key != "document"}
        return {"document": payload.get("document", ""), "metadata": metadata, "distance": 1.0}

    def sources(self, batch_size: int = 1000) -> dict[str, int]:
        """Every distinct `source` in the collection, with its chunk count.

        Asks for the one payload field rather than `documents()`'s whole text,
        which on the real collection is several megabytes per call.
        """
        if not self._exists():
            return {}
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=batch_size,
                offset=offset,
                with_payload=["source"],
                with_vectors=False,
            )
            for point in points:
                source = (point.payload or {}).get("source")
                if source:
                    counts[source] = counts.get(source, 0) + 1
            if offset is None:
                break
        return counts

    def count(self) -> int:
        if not self._exists():
            return 0
        return int(self._client.count(collection_name=self._collection, exact=True).count)

    def reset(self) -> None:
        if self._exists():
            self._client.delete_collection(self._collection)


def Store(persist_dir: Path | None = None, collection: str | None = None) -> VectorStore:
    if cfg.store_backend == "chroma":
        return ChromaStore(persist_dir=persist_dir, collection=collection)
    if cfg.store_backend == "qdrant":
        return QdrantStore(collection=collection)
    raise ValueError(f"Unsupported SB_STORE={cfg.store_backend!r}; expected 'chroma' or 'qdrant'.")
