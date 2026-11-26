from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

from app.config.settings import Settings
from app.core.models import AnswerSource, AskResponse, RetrievedChunk
from app.db.database import Database
from app.db.repository import Repository
from app.generation.generator import (
    CITATION_RE,
    AnswerGenerator,
    QueryRewriter,
    build_sources,
    format_sources,
    sanitize_answer,
    select_sources,
)
from app.generation.llm import LLMClient
from app.ingestion.service import IngestionService
from app.retrieval.embeddings import Embedder
from app.retrieval.retriever import HybridRetriever
from app.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    settings: Settings
    database: Database
    repository: Repository
    embedder: Embedder
    vector_store: QdrantVectorStore
    retriever: HybridRetriever
    ingestion: IngestionService
    llm: LLMClient
    rewriter: QueryRewriter
    generator: AnswerGenerator
    ingest_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    rag: RAGPipeline | None = None

    @classmethod
    def create(cls, settings: Settings) -> AppServices:
        database = Database(settings)
        repository = Repository(database)
        embedder = Embedder(settings)
        vector_store = QdrantVectorStore(settings)
        retriever = HybridRetriever(settings, embedder, vector_store, repository)
        ingestion = IngestionService(settings, repository, embedder, vector_store)
        llm = LLMClient(settings)
        rewriter = QueryRewriter(settings, llm)
        generator = AnswerGenerator(settings, llm)
        instance = cls(settings, database, repository, embedder, vector_store, retriever,
                       ingestion, llm, rewriter, generator)
        instance.rag = RAGPipeline(instance)
        return instance

    async def initialize(self) -> None:
        await self.database.initialize()
        dimension = await self.embedder.dimension()
        await self.vector_store.initialize(dimension)

    async def close(self) -> None:
        await self.database.close()


class RAGPipeline:
    def __init__(self, services: AppServices) -> None:
        self.services = services
        self.repository = services.repository
        self.retriever = services.retriever
        self.rewriter = services.rewriter
        self.generator = services.generator
        self.llm = services.llm

    async def prepare(self, query_id: str, user_id: str, session_id: str, question: str,
                      roles: list[str], doc_types: list[str] | None):
        timings: dict[str, float] = {}
        started = time.perf_counter()
        history = await self.repository.history(session_id, user_id, self.services.settings.history_messages)
        rewritten, rewrite_usage = await self.rewriter.rewrite(question, history)
        timings["rewrite_ms"] = elapsed(started)
        started = time.perf_counter()
        result = await self.retriever.search(rewritten, roles=roles, doc_types=doc_types)
        timings["retrieval_ms"] = elapsed(started)
        logger.info("RAG query_id=%s rewritten=%r chunks=%s", query_id, rewritten,
                    [{"id": item.chunk.id, "score": round(item.score, 6),
                      "dense": item.dense_score, "sparse": item.sparse_score} for item in result.chunks])
        return history, rewritten, result, timings, rewrite_usage

    async def ask(self, user_id: str, session_id: str, question: str, roles: list[str],
                  doc_types: list[str] | None = None) -> AskResponse:
        query_id = str(uuid.uuid4())
        total_started = time.perf_counter()
        await self.repository.create_query(query_id, user_id, session_id, question)
        try:
            history, rewritten, retrieval, timings, rewrite_usage = await self.prepare(
                query_id, user_id, session_id, question, roles, doc_types
            )
            status: Literal["answered", "not_found"] = "not_found"
            sources: list[AnswerSource] = []
            selected_chunks: list[RetrievedChunk] = []
            usage = {
                "prompt_tokens": rewrite_usage.prompt_tokens,
                "completion_tokens": rewrite_usage.completion_tokens,
                "rewrite_prompt_tokens": rewrite_usage.prompt_tokens,
                "rewrite_completion_tokens": rewrite_usage.completion_tokens,
                "generation_prompt_tokens": 0,
                "generation_completion_tokens": 0,
            }
            if retrieval.below_threshold:
                answer = self.not_found_text()
            else:
                started = time.perf_counter()
                raw_answer, llm_usage = await self.generator.generate(question, history, retrieval.chunks)
                answer = raw_answer
                timings["generation_ms"] = elapsed(started)
                if self.is_not_found(answer):
                    answer = self.not_found_text()
                else:
                    sources = select_sources(answer, build_sources(retrieval.chunks))
                    if sources or self.is_clarification(answer):
                        status = "answered"
                        selected_chunks = retrieval.chunks
                    else:
                        answer = self.not_found_text()
                usage["prompt_tokens"] += llm_usage.prompt_tokens
                usage["completion_tokens"] += llm_usage.completion_tokens
                usage["generation_prompt_tokens"] = llm_usage.prompt_tokens
                usage["generation_completion_tokens"] = llm_usage.completion_tokens
            timings["total_ms"] = elapsed(total_started)
            if sources:
                answer = answer.rstrip() + "\n\nИсточники:\n" + format_sources(sources)
            await self.repository.complete_query(
                query_id, rewritten_query=rewritten, answer=answer, status=status,
                chunks=selected_chunks, timings_ms=timings_ms_with_usage(timings), token_usage=usage
            )
            await self.repository.add_message(session_id, user_id, "user", question, query_id)
            await self.repository.add_message(session_id, user_id, "assistant", answer, query_id)
            logger.info("RAG complete query_id=%s status=%s timings_ms=%s tokens=%s", query_id, status, timings, usage)
            return AskResponse(query_id=query_id, answer=answer, status=status, sources=sources,
                               rewritten_query=rewritten, timings_ms=timings)
        except Exception:
            timings = locals().get("timings", {})
            timings["total_ms"] = elapsed(total_started)
            answer = "Не удалось получить ответ. Попробуйте ещё раз немного позже."
            await self.repository.complete_query(
                query_id, rewritten_query=locals().get("rewritten", question), answer=answer, status="error",
                chunks=[], timings_ms=timings, token_usage={"prompt_tokens": 0, "completion_tokens": 0}
            )
            logger.exception("RAG request failed query_id=%s", query_id)
            return AskResponse(query_id=query_id, answer=answer, status="error", sources=[],
                               rewritten_query=locals().get("rewritten", question), timings_ms=timings)

    async def stream(self, user_id: str, session_id: str, question: str, roles: list[str],
                     doc_types: list[str] | None = None):
        """Yield JSON event dictionaries; the API serializes them as SSE."""
        query_id = str(uuid.uuid4())
        total_started = time.perf_counter()
        await self.repository.create_query(query_id, user_id, session_id, question)
        yield {"event": "meta", "data": {"query_id": query_id}}
        try:
            history, rewritten, retrieval, timings, rewrite_usage = await self.prepare(
                query_id, user_id, session_id, question, roles, doc_types
            )
            if retrieval.below_threshold:
                answer = self.not_found_text()
                yield {"event": "token", "data": {"text": answer}}
                await self._finish_stream(query_id, user_id, session_id, question, answer, "not_found", [],
                                          rewritten, [], timings, {
                                              "prompt_tokens": rewrite_usage.prompt_tokens,
                                              "completion_tokens": rewrite_usage.completion_tokens,
                                              "rewrite_prompt_tokens": rewrite_usage.prompt_tokens,
                                              "rewrite_completion_tokens": rewrite_usage.completion_tokens,
                                              "generation_prompt_tokens": 0,
                                              "generation_completion_tokens": 0,
                                          },
                                          total_started)
                yield {"event": "done", "data": {"status": "not_found", "sources": []}}
                return
            system, user = self.generator.messages(question, history, retrieval.chunks)
            fragments: list[str] = []
            generation_started = time.perf_counter()
            usage = {
                "prompt_tokens": rewrite_usage.prompt_tokens,
                "completion_tokens": rewrite_usage.completion_tokens,
                "rewrite_prompt_tokens": rewrite_usage.prompt_tokens,
                "rewrite_completion_tokens": rewrite_usage.completion_tokens,
                "generation_prompt_tokens": 0,
                "generation_completion_tokens": 0,
            }
            stream_usage: dict[str, int] = {}

            async for fragment in self.llm.stream(system, user, usage_sink=stream_usage):
                fragments.append(fragment)
                yield {"event": "token", "data": {"text": fragment}}
            timings["generation_ms"] = elapsed(generation_started)
            usage["generation_prompt_tokens"] = stream_usage.get("prompt_tokens", 0)
            usage["generation_completion_tokens"] = stream_usage.get("completion_tokens", 0)
            usage["prompt_tokens"] += usage["generation_prompt_tokens"]
            usage["completion_tokens"] += usage["generation_completion_tokens"]
            raw_answer = "".join(fragments)
            answer = sanitize_answer(raw_answer, len(retrieval.chunks))
            if answer != raw_answer.strip():
                yield {"event": "replace", "data": {"text": answer}}
            status = "not_found" if self.is_not_found(answer) else "answered"
            sources = select_sources(answer, build_sources(retrieval.chunks))
            if status == "not_found" or (not sources and not self.is_clarification(answer)):
                status = "not_found"
                answer = self.not_found_text()
                yield {"event": "replace", "data": {"text": answer}}
                sources, used_chunks = [], []
            else:
                used_chunks = retrieval.chunks
                if sources:
                    suffix = "\n\nИсточники:\n" + format_sources(sources)
                    answer += suffix
                    yield {"event": "token", "data": {"text": suffix}}
            await self._finish_stream(query_id, user_id, session_id, question, answer, status, sources,
                                      rewritten, used_chunks, timings, usage, total_started)
            yield {"event": "done", "data": {"status": status,
                                             "sources": [source.model_dump(mode="json") for source in sources]}}
        except Exception:
            logger.exception("Streaming RAG request failed query_id=%s", query_id)
            answer = "Не удалось получить ответ. Попробуйте ещё раз немного позже."
            timings = locals().get("timings", {})
            await self.repository.complete_query(
                query_id, rewritten_query=locals().get("rewritten", question), answer=answer, status="error",
                chunks=[], timings_ms=timings, token_usage={"prompt_tokens": 0, "completion_tokens": 0}
            )
            yield {"event": "replace", "data": {"text": answer}}
            yield {"event": "done", "data": {"status": "error", "sources": []}}

    async def _finish_stream(self, query_id, user_id, session_id, question, answer, status, sources,
                             rewritten, chunks, timings, usage, total_started):
        timings["total_ms"] = elapsed(total_started)
        await self.repository.complete_query(
            query_id, rewritten_query=rewritten, answer=answer, status=status,
            chunks=chunks, timings_ms=timings, token_usage=usage
        )
        await self.repository.add_message(session_id, user_id, "user", question, query_id)
        await self.repository.add_message(session_id, user_id, "assistant", answer, query_id)

    def not_found_text(self) -> str:
        return (f"В базе знаний нет достаточной информации для ответа. "
                f"Обратитесь к ответственному: {self.services.settings.responsible_contact}.")

    @staticmethod
    def is_clarification(answer: str) -> bool:
        """Only a question-shaped response may omit factual citations."""
        return answer.strip().endswith("?") and not CITATION_RE.search(answer)

    @staticmethod
    def is_not_found(answer: str) -> bool:
        lowered = answer.lower()
        return any(marker in lowered for marker in (
            "нет достаточной информации", "нет информации", "не найдена информация",
            "не содержит информации", "не удалось найти информацию",
        ))


def elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def timings_ms_with_usage(timings: dict[str, float]) -> dict[str, float]:
    return timings
