from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from app.api.schemas import AskRequest, FeedbackRequest, IngestRequest
from app.config.settings import Settings, get_settings
from app.core.models import AskResponse, IngestResult
from app.core.services import AppServices

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services = AppServices.create(settings)
        app.state.services = services
        await services.initialize()
        if settings.auto_ingest:
            async with services.ingest_lock:
                logger.info("Automatic document ingestion: %s", (await services.ingestion.ingest(remove_missing=True)).model_dump())
        from app.bots.telegram import run_telegram_bot
        bot_task = asyncio.create_task(run_telegram_bot(services))
        try:
            yield
        finally:
            bot_task.cancel()
            with suppress(asyncio.CancelledError):
                await bot_task
            await services.close()

    app = FastAPI(title="Company Knowledge RAG", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> dict[str, str]:
        try:
            services: AppServices = request.app.state.services
            await services.vector_store.healthcheck()
            return {"status": "ok", "qdrant": "ok"}
        except Exception as exc:
            logger.warning("Health check failed: %s", exc)
            raise HTTPException(status_code=503, detail="Storage is unavailable") from exc

    @app.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return FileResponse(settings.project_root / "web" / "index.html")

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request) -> AskResponse:
        services: AppServices = request.app.state.services
        allowed = await services.repository.check_rate_limit(
            settings.web_demo_user_id, settings.rate_limit_requests, settings.rate_limit_window_seconds
        )
        if not allowed:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        assert services.rag is not None
        roles = resolve_web_roles(payload.roles, settings.default_web_roles)
        response = await services.rag.ask(
            user_id=settings.web_demo_user_id,
            session_id=f"web:{payload.session_id}",
            question=payload.question.strip(),
            roles=roles,
            doc_types=payload.doc_types,
        )
        if response.status == "error":
            raise HTTPException(status_code=503, detail=response.answer)
        return response

    @app.post("/ask/stream")
    async def ask_stream(payload: AskRequest, request: Request) -> StreamingResponse:
        services: AppServices = request.app.state.services
        allowed = await services.repository.check_rate_limit(
            settings.web_demo_user_id, settings.rate_limit_requests, settings.rate_limit_window_seconds
        )
        if not allowed:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        async def events():
            assert services.rag is not None
            roles = resolve_web_roles(payload.roles, settings.default_web_roles)
            generator = services.rag.stream(
                user_id=settings.web_demo_user_id,
                session_id=f"web:{payload.session_id}",
                question=payload.question.strip(),
                roles=roles,
                doc_types=payload.doc_types,
            )
            async for item in generator:
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/feedback")
    async def feedback(query_id: str, payload: FeedbackRequest, request: Request) -> dict[str, bool]:
        if payload.user_id != settings.web_demo_user_id:
            raise HTTPException(status_code=403, detail="Feedback is allowed only for the demo user")
        saved = await request.app.state.services.repository.save_feedback(
            query_id, settings.web_demo_user_id, payload.value
        )
        if not saved:
            raise HTTPException(status_code=404, detail="Query not found or belongs to another user")
        return {"saved": True}

    @app.post("/ingest", response_model=IngestResult)
    async def ingest(payload: IngestRequest, request: Request,
                     x_ingest_key: str = Header(default="")) -> IngestResult:
        if not settings.ingest_api_key or x_ingest_key != settings.ingest_api_key:
            raise HTTPException(status_code=403, detail="Invalid ingestion API key")
        target = settings.docs_dir.resolve()
        if payload.path:
            candidate = Path(payload.path)
            target = (candidate if candidate.is_absolute() else settings.docs_dir / candidate).resolve()
            if not target.is_relative_to(settings.docs_dir.resolve()):
                raise HTTPException(status_code=400, detail="Ingestion path must be inside DOCS_DIR")
        if payload.remove_missing and target != settings.docs_dir.resolve():
            raise HTTPException(status_code=400, detail="remove_missing is allowed only for the document root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path does not exist")
        services: AppServices = request.app.state.services
        async with services.ingest_lock:
            result = await services.ingestion.ingest(target, remove_missing=payload.remove_missing)
            if result.errors:
                raise HTTPException(status_code=422, detail=result.model_dump())
            return result

    @app.get("/stats")
    async def stats(request: Request) -> dict:
        return await request.app.state.services.repository.stats()

    return app


def resolve_web_roles(requested: list[str] | None, allowed: list[str]) -> list[str]:
    """The public demo cannot elevate itself to roles absent from server configuration."""
    allowed_set = set(allowed) or {"employee"}
    if requested is None:
        return sorted(allowed_set)
    requested_set = set(requested)
    if not requested_set.issubset(allowed_set):
        raise HTTPException(status_code=403, detail="Requested role is not allowed for this user")
    return sorted(requested_set)


app = create_app()
