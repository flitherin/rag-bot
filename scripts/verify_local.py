from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import Settings
from app.core.services import AppServices


class DeterministicEmbedder:
    """Integration-test embedder: no model download, real Qdrant and SQLite APIs."""

    def __init__(self, dimension: int = 32) -> None:
        self._dimension = dimension

    async def dimension(self) -> int:
        return self._dimension

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def embed_documents(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self._dimension
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode()).digest()
                vector[digest[0] % self._dimension] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


async def verify_ingestion() -> None:
    settings = Settings(
        app_env="test",
        sqlite_path=Path("data/verification.db").resolve(),
        docs_dir=Path("data/docs").resolve(),
        chunk_min_tokens=64,
        chunk_max_tokens=220,
        llm_api_key="test",
    )
    services = AppServices.create(settings)
    services.embedder = DeterministicEmbedder()
    services.ingestion.embedder = services.embedder
    services.retriever.embedder = services.embedder
    services.vector_store.client.close()
    from qdrant_client import QdrantClient
    services.vector_store.client = QdrantClient(location=":memory:")
    try:
        await services.initialize()
        result = await services.ingestion.ingest(remove_missing=True)
        assert not result.errors, result.errors
        assert len(result.indexed) >= 5, result
        assert result.chunks > 0
        repeated = await services.ingestion.ingest(remove_missing=True)
        assert len(repeated.skipped) == len(result.indexed), repeated
        assert not repeated.indexed
        chunks = await services.repository.all_chunks()
        assert all(chunk.token_count <= 220 for chunk in chunks)
        pdf_chunks = [chunk for chunk in chunks if chunk.doc_type == "pdf"]
        assert pdf_chunks and all(chunk.page for chunk in pdf_chunks)
        retrieval = await services.retriever.search("основной отпуск", roles=["employee"])
        assert retrieval.chunks
        assert await services.repository.save_feedback("missing", "user", 1) is False
        print({
            "indexed": len(result.indexed),
            "chunks": result.chunks,
            "max_tokens": max(chunk.token_count for chunk in chunks),
            "pdf_pages": sorted({chunk.page for chunk in pdf_chunks}),
            "incremental_skipped": len(repeated.skipped),
        })
    finally:
        await services.close()
        for suffix in ("", "-shm", "-wal"):
            Path(str(settings.sqlite_path) + suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    import asyncio
    asyncio.run(verify_ingestion())
