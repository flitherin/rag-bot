from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.config.settings import Settings
from app.core.services import AppServices


class TestEmbedder:
    async def dimension(self) -> int:
        return 32

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def embed_documents(self, texts):
        result = []
        for text in texts:
            vector = [0.0] * 32
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode()).digest()
                vector[digest[0] % 32] += 1
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            result.append([value / norm for value in vector])
        return result


async def make_services(tmp_path: Path) -> AppServices:
    docs = tmp_path / "docs"
    docs.mkdir(parents=True)
    settings = Settings(
        app_env="test", docs_dir=docs, sqlite_path=tmp_path / "test.db",
        chunk_min_tokens=32, chunk_max_tokens=100, llm_api_key="test",
        auto_ingest=False, relevance_threshold=0.9,
    )
    services = AppServices.create(settings)
    services.embedder = TestEmbedder()
    services.ingestion.embedder = services.embedder
    services.retriever.embedder = services.embedder
    services.vector_store.client.close()
    services.vector_store.client = QdrantClient(location=":memory:", check_compatibility=False)
    await services.initialize()
    return services


@pytest.mark.asyncio
async def test_incremental_ingestion_and_acl_search(tmp_path: Path) -> None:
    services = await make_services(tmp_path)
    path = services.settings.docs_dir / "policy.md"
    path.write_text("# Leave\nAnnual leave consists of twenty eight calendar days for every employee.", encoding="utf-8")
    try:
        first = await services.ingestion.ingest()
        assert first.indexed == ["policy.md"] and not first.errors
        second = await services.ingestion.ingest()
        assert second.skipped == ["policy.md"]
        doc_id = (await services.repository.get_document("policy.md")).doc_id
        await services.vector_store.delete_document(doc_id)
        repaired = await services.ingestion.ingest()
        assert repaired.indexed == ["policy.md"]
        assert await services.vector_store.document_chunk_count(doc_id) == 1
        found = await services.retriever.search("annual leave", roles=["employee"])
        assert found.chunks[0].chunk.filename == "policy.md"

        record = await services.repository.get_document("policy.md")
        chunks = await services.repository.all_chunks()
        protected = [chunk.model_copy(update={"access_roles": ["security"]}) for chunk in chunks]
        await services.vector_store.replace_document(record.doc_id, protected, await services.embedder.embed_documents([c.text for c in protected]))
        record.access_roles = ["security", "admin"]
        await services.repository.replace_document(record, protected)
        hidden = await services.retriever.search("annual leave", roles=["employee"])
        assert hidden.below_threshold and not hidden.chunks
        visible = await services.retriever.search("annual leave", roles=["security"])
        assert visible.chunks
        admin_visible = await services.retriever.search("annual leave", roles=["admin"])
        assert admin_visible.chunks
        admin_secret = await services.retriever.search("salary", roles=["admin"], doc_types=[])
        assert isinstance(admin_secret.chunks, list)
        no_documents = await services.retriever.search("annual leave", roles=["employee"], doc_types=["pdf"])
        assert no_documents.below_threshold and not no_documents.chunks
        empty_database = await make_services(tmp_path / "empty")
        try:
            empty_result = await empty_database.retriever.search("anything", roles=["employee"])
            assert empty_result.below_threshold and not empty_result.chunks
        finally:
            await empty_database.close()

        path.write_text("# Broken\n", encoding="utf-8")
        failed = await services.ingestion.ingest(remove_missing=True)
        assert failed.errors["policy.md"] and failed.deleted == []
        assert await services.repository.all_chunks()

        path.unlink()
        deleted = await services.ingestion.ingest(remove_missing=True)
        assert deleted.deleted == ["policy.md"]
        assert not await services.repository.all_chunks()
    finally:
        await services.close()


@pytest.mark.asyncio
async def test_history_feedback_rate_limit_and_stats(tmp_path: Path) -> None:
    services = await make_services(tmp_path)
    try:
        repository = services.repository
        await repository.create_query("q1", "user", "session", "Unknown question")
        await repository.complete_query("q1", rewritten_query="Unknown question", answer="Not found", status="not_found",
                                        chunks=[], timings_ms={"total_ms": 1}, token_usage={})
        assert await repository.save_feedback("q1", "other", -1) is False
        assert await repository.save_feedback("q1", "user", -1) is True
        assert await repository.save_feedback("q1", "user", 1) is True
        for number in range(8):
            await repository.add_message("session", "user", "user" if number % 2 == 0 else "assistant", str(number))
        await repository.add_message("session", "other", "user", "secret")
        assert [int(row["content"]) for row in await repository.history("session", "user", 6)] == [2, 3, 4, 5, 6, 7]
        assert await repository.history("session", "other", 6) == [{"role": "user", "content": "secret"}]
        assert await repository.check_rate_limit("limited", 1, 60)
        assert not await repository.check_rate_limit("limited", 1, 60)
        stats = await repository.stats()
        assert stats["total_queries"] == 1 and stats["not_found_rate"] == 1
        assert stats["negative_feedback_rate"] == 0
    finally:
        await services.close()
