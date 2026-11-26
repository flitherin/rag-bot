from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, desc, func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.core.models import Chunk, RetrievedChunk
from app.db.database import Database
from app.db.models import (
    ChunkRecord,
    DocumentRecord,
    FeedbackRecord,
    MessageRecord,
    QueryRecord,
    RateLimitRecord,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


class Repository:
    def __init__(self, database: Database) -> None:
        self.database = database

    async def get_document(self, path: str) -> DocumentRecord | None:
        async with self.database.session() as session:
            return await session.scalar(select(DocumentRecord).where(DocumentRecord.path == path))

    async def list_document_paths(self) -> set[str]:
        async with self.database.session() as session:
            result = await session.scalars(select(DocumentRecord.path))
            return set(result.all())

    async def replace_document(self, document: DocumentRecord, chunks: list[Chunk]) -> None:
        async with self.database.session() as session:
            await session.merge(document)
            await session.execute(delete(ChunkRecord).where(ChunkRecord.doc_id == document.doc_id))
            session.add_all([ChunkRecord(id=chunk.id, doc_id=chunk.doc_id, ordinal=chunk.ordinal,
                                         text=chunk.text, payload=chunk.model_dump(mode="json")) for chunk in chunks])
            await session.commit()

    async def delete_document(self, doc_id: str) -> None:
        async with self.database.session() as session:
            await session.execute(delete(ChunkRecord).where(ChunkRecord.doc_id == doc_id))
            await session.execute(delete(DocumentRecord).where(DocumentRecord.doc_id == doc_id))
            await session.commit()

    async def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        async with self.database.session() as session:
            rows = await session.scalars(select(ChunkRecord).where(ChunkRecord.id.in_(chunk_ids)))
            return {row.id: Chunk.model_validate(row.payload) for row in rows}

    async def all_chunks(self) -> list[Chunk]:
        async with self.database.session() as session:
            rows = await session.scalars(select(ChunkRecord))
            return [Chunk.model_validate(row.payload) for row in rows]

    async def add_message(self, session_id: str, user_id: str, role: str, content: str,
                          query_id: str | None = None) -> None:
        async with self.database.session() as session:
            session.add(MessageRecord(session_id=session_id, user_id=user_id, role=role, content=content, query_id=query_id))
            await session.commit()

    async def history(self, session_id: str, user_id: str, limit: int) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        async with self.database.session() as session:
            result = await session.scalars(
                select(MessageRecord).where(
                    MessageRecord.session_id == session_id,
                    MessageRecord.user_id == user_id,
                )
                .order_by(desc(MessageRecord.id)).limit(limit)
            )
            return [{"role": row.role, "content": row.content} for row in reversed(result.all())]

    async def create_query(self, query_id: str, user_id: str, session_id: str, question: str) -> None:
        async with self.database.session() as session:
            session.add(QueryRecord(id=query_id, user_id=user_id, session_id=session_id, question=question))
            await session.commit()

    async def complete_query(
        self,
        query_id: str,
        *,
        rewritten_query: str,
        answer: str,
        status: str,
        chunks: list[RetrievedChunk],
        timings_ms: dict[str, float],
        token_usage: dict[str, int],
    ) -> None:
        payload = [{"chunk_id": item.chunk.id, "doc_id": item.chunk.doc_id,
                    "filename": item.chunk.filename, "score": item.score,
                    "rrf_score": item.rrf_score} for item in chunks]
        async with self.database.session() as session:
            row = await session.get(QueryRecord, query_id)
            if row is not None:
                row.rewritten_query = rewritten_query
                row.answer = answer
                row.status = status
                row.retrieved_chunks = payload
                row.timings_ms = timings_ms
                row.token_usage = token_usage
                await session.commit()

    async def save_feedback(self, query_id: str, user_id: str, value: int) -> bool:
        async with self.database.session() as session:
            owner = await session.scalar(select(QueryRecord.user_id).where(QueryRecord.id == query_id))
            if owner != user_id:
                return False
            statement = sqlite_insert(FeedbackRecord).values(query_id=query_id, user_id=user_id, value=value)
            statement = statement.on_conflict_do_update(
                index_elements=["query_id", "user_id"], set_={"value": value, "created_at": utcnow()}
            )
            await session.execute(statement)
            await session.commit()
            return True

    async def check_rate_limit(self, user_id: str, limit: int, window_seconds: int) -> bool:
        now = time.time()
        cutoff = now - window_seconds
        async with self.database.session() as session:
            await session.execute(delete(RateLimitRecord).where(RateLimitRecord.created_at_epoch < cutoff))
            count = await session.scalar(
                select(func.count(RateLimitRecord.id)).where(
                    RateLimitRecord.user_id == user_id, RateLimitRecord.created_at_epoch >= cutoff
                )
            )
            if (count or 0) >= limit:
                await session.commit()
                return False
            session.add(RateLimitRecord(user_id=user_id, created_at_epoch=now))
            await session.commit()
            return True

    async def stats(self) -> dict[str, Any]:
        async with self.database.session() as session:
            total = await session.scalar(select(func.count(QueryRecord.id))) or 0
            not_found = await session.scalar(
                select(func.count(QueryRecord.id)).where(QueryRecord.status == "not_found")
            ) or 0
            negative = await session.scalar(select(func.count(FeedbackRecord.id)).where(FeedbackRecord.value == -1)) or 0
            feedback = await session.scalar(select(func.count(FeedbackRecord.id))) or 0
            unanswered_query = (
                select(QueryRecord.question, func.count(QueryRecord.id).label("count"))
                .where(QueryRecord.status == "not_found")
                .group_by(func.lower(func.trim(QueryRecord.question)))
                .order_by(desc("count"), QueryRecord.question)
                .limit(10)
            )
            unanswered = (await session.execute(unanswered_query)).all()
            return {
                "total_queries": total,
                "not_found_count": not_found,
                "not_found_rate": not_found / total if total else 0.0,
                "negative_feedback_count": negative,
                "negative_feedback_rate": negative / feedback if feedback else 0.0,
                "top_unanswered_questions": [{"question": question, "count": count} for question, count in unanswered],
            }
