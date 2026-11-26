from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config.settings import Settings
from app.core.models import Chunk

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection = settings.qdrant_collection
        self.client = QdrantClient(url=settings.qdrant_url, timeout=int(settings.qdrant_timeout_seconds))

    async def initialize(self, dimension: int) -> None:
        await asyncio.to_thread(self._initialize, dimension)

    async def healthcheck(self) -> None:
        await asyncio.to_thread(self.client.get_collection, self.collection)

    def _initialize(self, dimension: int) -> None:
        try:
            info = self.client.get_collection(self.collection)
        except UnexpectedResponse as exc:
            if exc.status_code != 404:
                raise
            info = None
        except ValueError as exc:
            # Qdrant's local implementation raises ValueError instead of HTTP 404.
            if "not found" not in str(exc).lower():
                raise
            info = None
        if info is None:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
        else:
            vectors = info.config.params.vectors
            existing = vectors.size if isinstance(vectors, models.VectorParams) else None
            if existing is not None and existing != dimension:
                raise RuntimeError(
                    f"Qdrant collection dimension {existing} != embedding dimension {dimension}; "
                    "use a new collection or reindex after removing the old one"
                )
            self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD, wait=True)
            self.client.create_payload_index(self.collection, "access_roles", models.PayloadSchemaType.KEYWORD, wait=True)
            self.client.create_payload_index(self.collection, "doc_type", models.PayloadSchemaType.KEYWORD, wait=True)

    async def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        await asyncio.to_thread(self._replace_document, doc_id, chunks, vectors)

    def _replace_document(self, doc_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have one embedding")
        points = [models.PointStruct(id=chunk.id, vector=vector, payload=chunk.model_dump(mode="json"))
                  for chunk, vector in zip(chunks, vectors)]
        if points:
            self.client.upsert(self.collection, points=points, wait=True)
        self._delete_stale(doc_id, {chunk.id for chunk in chunks})

    def _delete_stale(self, doc_id: str, keep_ids: set[str]) -> None:
        offset = None
        stale: list[models.ExtendedPointId] = []
        while True:
            records, offset = self.client.scroll(
                self.collection,
                scroll_filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale.extend(record.id for record in records if str(record.id) not in keep_ids)
            if offset is None:
                break
        if stale:
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=stale), wait=True)

    async def delete_document(self, doc_id: str) -> None:
        await asyncio.to_thread(
            self.client.delete,
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
            ),
            wait=True,
        )

    async def document_chunk_count(self, doc_id: str) -> int:
        response = await asyncio.to_thread(
            self.client.count,
            collection_name=self.collection,
            count_filter=models.Filter(must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
            ]),
            exact=True,
        )
        return response.count

    async def search(
        self,
        vector: list[float],
        *,
        limit: int,
        roles: list[str],
        doc_types: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        return await asyncio.to_thread(self._search, vector, limit, roles, doc_types)

    def _search(self, vector: list[float], limit: int, roles: list[str], doc_types: list[str] | None) -> list[tuple[str, float]]:
        conditions: list[models.Condition] = []
        normalized_roles = {role.strip() for role in roles if role.strip()}
        if "admin" not in normalized_roles:
            conditions.append(
                models.FieldCondition(key="access_roles", match=models.MatchAny(any=allowed_roles(normalized_roles)))
            )
        if doc_types:
            conditions.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=doc_types)))
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=False,
            with_vectors=False,
        )
        return [(str(point.id), float(point.score)) for point in response.points]


def allowed_roles(roles: Iterable[str]) -> list[str]:
    normalized = {role.strip() for role in roles if role.strip()}
    normalized.add("all")
    return sorted(normalized)
