"""Qdrant vector store: collection lifecycle, upsert, k-NN search, delete.

Wraps :mod:`qdrant_client` so the rest of the app talks to one class. Point
ids are deterministic ``uuid5(bug_id)`` values (existing rows keep whatever
id is stored in ``bugs.embedding_id``). Deterministic ids make re-embeds
idempotent: a crash between the Qdrant upsert and the SQLite commit can never
leave a zombie ``embedding_id`` pointing at a deleted point. Payload carries
``bug_id``, ``source``, ``package``, ``title``, ``content_hash``,
``updated_at``.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from blinker.embed.base import Vector
from blinker.models.bug import Bug

log = logging.getLogger(__name__)

COLLECTION = "bugs"
_DISTANCE = qm.Distance.COSINE

_POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://blinker/points")


def point_id_for_bug(bug_id: int) -> str:
    """Deterministic Qdrant point id for a bug (idempotent re-embeds)."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"bug:{bug_id}"))


@dataclass(slots=True)
class Hit:
    """A k-NN search hit for one query bug."""

    query_bug_id: int
    neighbor_bug_id: int
    score: float
    neighbor_source: str
    neighbor_title: str


class QdrantStore:
    """Synchronous wrapper around :class:`QdrantClient`.

    Works with both local (``http://localhost:6333``) and hosted Qdrant.
    """

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection: str = COLLECTION,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection = collection
        if client is not None:
            self._client = client
        else:
            self._client = QdrantClient(url=url, api_key=api_key, timeout=30.0)

    @property
    def client(self) -> QdrantClient:
        return self._client

    def ensure_collection(self, dim: int) -> None:
        """Create the collection if missing; no-op otherwise.

        Dimensionality is fixed at creation. If the existing collection has a
        different dim we raise rather than silently corrupting it.
        """
        cols = {c.name: c for c in self._client.get_collections().collections}
        if self.collection in cols:
            existing_dim = self._get_collection_dim()
            if existing_dim != dim:
                raise RuntimeError(
                    f"Qdrant collection {self.collection!r} exists with dim="
                    f"{existing_dim}; expected dim={dim}. Drop and recreate it."
                )
            return

        log.info("creating Qdrant collection %r (dim=%d, cosine)", self.collection, dim)
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=dim, distance=_DISTANCE),
        )
        self._client.create_payload_index(
            collection_name=self.collection,
            field_name="package",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        self._client.create_payload_index(
            collection_name=self.collection,
            field_name="source",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )

    def _get_collection_dim(self) -> int:
        info = self._client.get_collection(self.collection)
        cfg = info.config.params.vectors
        # qdrant may return VectorParams or a dict mapping name->VectorParams.
        if isinstance(cfg, qm.VectorParams):
            return cfg.size
        # named-vectors case: take the default ("") entry.
        if isinstance(cfg, dict):
            default = cfg.get("") or next(iter(cfg.values()))
            return default.size
        raise RuntimeError(f"unexpected vectors config shape: {cfg!r}")

    def upsert_bug(self, bug: Bug, vector: Vector) -> None:
        """Insert/overwrite one bug point. ``bug.embedding_id`` is (re)assigned."""
        point_id = bug.embedding_id or point_id_for_bug(bug.id)  # type: ignore[arg-type]
        self._client.upsert(
            collection_name=self.collection,
            points=[
                qm.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "bug_id": bug.id,
                        "source": bug.source.value,
                        "source_id": bug.source_id,
                        "package": bug.package,
                        "title": bug.title,
                        "content_hash": bug.content_hash,
                        "updated_at": (bug.updated_at or datetime.now(timezone.utc)).isoformat(),
                    },
                )
            ],
        )

    def upsert_batch(self, items: list[tuple[Bug, Vector]]) -> None:
        """Bulk upsert. Use for embedding pipeline throughput."""
        if not items:
            return
        points = []
        for bug, vec in items:
            point_id = bug.embedding_id or point_id_for_bug(bug.id)  # type: ignore[arg-type]
            bug.embedding_id = point_id
            points.append(
                qm.PointStruct(
                    id=point_id,
                    vector=vec,
                    payload={
                        "bug_id": bug.id,
                        "source": bug.source.value,
                        "source_id": bug.source_id,
                        "package": bug.package,
                        "title": bug.title,
                        "content_hash": bug.content_hash,
                        "updated_at": (bug.updated_at or datetime.now(timezone.utc)).isoformat(),
                    },
                )
            )
        self._client.upsert(collection_name=self.collection, points=points)

    def search_neighbors(
        self,
        query_vector: Vector,
        query_bug_id: int,
        top_k: int,
        package: str | None = None,
    ) -> list[Hit]:
        """k-NN search excluding the query bug itself.

        ``package`` is an optional exact-match filter to keep candidate sets
        tight (most duplicates live within the same package).
        """
        must_not = qm.Filter(
            must_not=[
                qm.FieldCondition(
                    key="bug_id",
                    match=qm.MatchValue(value=query_bug_id),
                )
            ]
        )
        flt: qm.Filter | None = must_not
        if package:
            flt = qm.Filter(
                must=[qm.FieldCondition(key="package", match=qm.MatchValue(value=package))],
                must_not=must_not.must_not,
            )

        res = self._client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            query_filter=flt,
        )
        hits: list[Hit] = []
        for scored in res.points:
            payload = scored.payload or {}
            hits.append(
                Hit(
                    query_bug_id=query_bug_id,
                    neighbor_bug_id=int(payload.get("bug_id", -1)),
                    score=float(scored.score or 0.0),
                    neighbor_source=str(payload.get("source", "")),
                    neighbor_title=str(payload.get("title", "")),
                )
            )
        return hits

    def retrieve_vector(self, point_id: str) -> Vector | None:
        """Fetch a stored vector by its point id (for k-NN queries)."""
        points = self._client.retrieve(
            collection_name=self.collection,
            ids=[point_id],
            with_vectors=True,
            with_payload=False,
        )
        if not points:
            return None
        v = points[0].vector
        if v is None:
            return None
        # named-vectors returns dict; default collection uses a single anonymous vec.
        if isinstance(v, dict):
            return list(next(iter(v.values())))
        return list(v)

    def delete_bug(self, point_id: str) -> None:
        self._client.delete(
            collection_name=self.collection,
            points_selector=qm.PointIdsList(points=[point_id]),
        )

    def delete_by_bug_ids(self, bug_ids: list[int]) -> None:
        """Delete all points whose payload matches one of the bug ids."""
        if not bug_ids:
            return
        _ids = [int(b) for b in bug_ids]
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="bug_id",
                    match=qm.MatchAny(any=_ids),
                )
            ]
        )
        point_ids: list[str] = []
        next_offset: str | None = None
        while True:
            points, next_offset = self._client.scroll(
                collection_name=self.collection,
                scroll_filter=flt,
                limit=200,
                offset=next_offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.extend(p.id for p in points)
            if next_offset is None:
                break
        if point_ids:
            self._client.delete(
                collection_name=self.collection,
                points_selector=qm.PointIdsList(points=point_ids),
            )

    def count(self) -> int:
        res = self._client.count(collection_name=self.collection, exact=True)
        return res.count

    def close(self) -> None:
        self._client.close()
