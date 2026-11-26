from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import Settings
from app.core.models import LLMUsage
from app.core.services import AppServices
from scripts.verify_local import DeterministicEmbedder


async def verify_api() -> None:
    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from app.main import create_app

    settings = Settings(
        app_env="test", sqlite_path=Path("data/api-verification.db").resolve(),
        docs_dir=Path("data/docs").resolve(), auto_ingest=False,
        llm_api_key="test", ingest_api_key="verification-key",
        chunk_min_tokens=64, chunk_max_tokens=220,
    )
    app = create_app(settings)

    original_create = AppServices.create

    def create_with_test_dependencies(configuration: Settings) -> AppServices:
        services = original_create(configuration)
        services.embedder = DeterministicEmbedder()
        services.ingestion.embedder = services.embedder
        services.retriever.embedder = services.embedder
        services.vector_store.client.close()
        services.vector_store.client = QdrantClient(location=":memory:", check_compatibility=False)
        return services

    AppServices.create = classmethod(lambda cls, configuration: create_with_test_dependencies(configuration))
    try:
        with TestClient(app) as client:
            services: AppServices = app.state.services

            async def fake_generate(question, history, chunks):
                return "Основной оплачиваемый отпуск составляет 28 календарных дней [1].", LLMUsage(prompt_tokens=10, completion_tokens=8)

            assert services.generator is not None
            services.generator.generate = fake_generate
            health = client.get("/health")
            assert health.status_code == 200, health.text
            unauthorized = client.post("/ingest", json={})
            assert unauthorized.status_code == 403
            ingested = client.post("/ingest", json={}, headers={"X-Ingest-Key": "verification-key"})
            assert ingested.status_code == 200, ingested.text
            assert len(ingested.json()["indexed"]) == 7
            response = client.post("/ask", json={
                "question": "Сколько длится отпуск?", "session_id": "verify",
                "user_id": "tester", "roles": ["employee"],
            })
            assert response.status_code == 200, response.text
            forbidden_role = client.post("/ask", json={"question": "q", "roles": ["admin"]})
            assert forbidden_role.status_code == 403
            payload = response.json()
            print({"status": payload["status"], "answer": payload["answer"][:140], "sources": len(payload["sources"])})
            assert payload["status"] == "answered", payload
            assert payload["sources"]
            feedback = client.post(f"/feedback?query_id={payload['query_id']}", json={"user_id": "web-demo", "value": 1})
            assert feedback.status_code == 200
            stats = client.get("/stats").json()
            assert stats["total_queries"] == 1
            print({"stats": stats, "health": health.json()})
    finally:
        AppServices.create = original_create
        for suffix in ("", "-shm", "-wal"):
            Path(str(settings.sqlite_path) + suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(verify_api())
