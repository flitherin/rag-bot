from __future__ import annotations

from typing import Any

import pytest
from fastapi import HTTPException

from app.config.settings import Settings
from app.core.models import Chunk, LLMResult, LLMUsage, QueryResult, RetrievedChunk
from app.core.services import RAGPipeline
from app.generation.generator import QueryRewriter
from app.main import resolve_web_roles
from eval import retrieval_metrics


class StubRepository:
    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}
        self.history_rows = [{"role": "user", "content": "Расскажи про отпуск"}]

    async def history(self, session_id: str, user_id: str, limit: int):
        return self.history_rows

    async def create_query(self, *args) -> None:
        pass

    async def complete_query(self, query_id: str, **kwargs) -> None:
        self.saved = kwargs

    async def add_message(self, *args, **kwargs) -> None:
        pass


class StubServices:
    def __init__(self, answer: str, *, below_threshold: bool = False) -> None:
        self.settings = Settings(llm_api_key="test", responsible_contact="@test")
        self.repository = StubRepository()
        chunk = Chunk(id="1", doc_id="d", filename="leave.md", doc_type="md", section="Leave",
                      text="28 days", token_count=2, ordinal=0, version="v1")
        retrieved = RetrievedChunk(chunk=chunk, score=0.9)
        self.retrieval = QueryResult(query="q", chunks=[retrieved], candidate_chunks=[retrieved],
                                     best_score=0.9, below_threshold=below_threshold)
        self.answer = answer
        self.rewrite_usage = LLMUsage(prompt_tokens=7, completion_tokens=3)

    async def prepare(self, *args, **kwargs):
        return [], "уточнённый вопрос", self.retrieval, {"rewrite_ms": 1, "retrieval_ms": 1}, self.rewrite_usage


class StubPipeline(RAGPipeline):
    def __init__(self, services: StubServices) -> None:
        self.services = services
        self.repository = services.repository
        self.generation_calls = 0

    async def prepare(self, *args, **kwargs):
        return await self.services.prepare(*args, **kwargs)

    async def generate_answer(self, answer: str) -> None:
        self.generation_calls += 1


@pytest.mark.asyncio
async def test_answer_without_citation_is_not_returned_as_grounded() -> None:
    services = StubServices("Отпуск длится 28 дней.")
    pipeline = StubPipeline(services)

    async def generate(*args):
        return services.answer, LLMUsage(prompt_tokens=20, completion_tokens=10)

    pipeline.generator = type("Generator", (), {"generate": generate})()
    response = await pipeline.ask("u", "s", "q", ["employee"])
    assert response.status == "not_found"
    assert response.sources == []
    assert services.repository.saved["token_usage"] == {
        "prompt_tokens": 27,
        "completion_tokens": 13,
        "rewrite_prompt_tokens": 7,
        "rewrite_completion_tokens": 3,
        "generation_prompt_tokens": 20,
        "generation_completion_tokens": 10,
    }


@pytest.mark.asyncio
async def test_retrieval_refusal_does_not_call_generation() -> None:
    services = StubServices("", below_threshold=True)
    pipeline = StubPipeline(services)
    pipeline.generator = type("Generator", (), {
        "generate": lambda *args: (_ for _ in ()).throw(AssertionError("Generation must not be called"))
    })()
    response = await pipeline.ask("u", "s", "q", ["employee"])
    assert response.status == "not_found"
    assert services.repository.saved["token_usage"]["prompt_tokens"] == 7


@pytest.mark.asyncio
async def test_single_clarification_can_be_answered_without_sources() -> None:
    services = StubServices("Вы имеете в виду ежегодный отпуск или отпуск без оплаты?")
    pipeline = StubPipeline(services)

    async def generate(*args):
        return services.answer, LLMUsage()

    pipeline.generator = type("Generator", (), {"generate": generate})()
    response = await pipeline.ask("u", "s", "q", ["employee"])
    assert response.status == "answered"


class StubLLM:
    async def complete(self, *args, **kwargs) -> LLMResult:
        return LLMResult(text="Сколько дней отпуск у новых сотрудников?", usage=LLMUsage(prompt_tokens=7, completion_tokens=3))


@pytest.mark.asyncio
async def test_rewrite_returns_usage_and_standalone_query() -> None:
    rewriter = QueryRewriter(Settings(llm_api_key="test"), StubLLM())
    query, usage = await rewriter.rewrite("А для новичков?", [{"role": "user", "content": "Отпуск"}])
    assert query == "Сколько дней отпуск у новых сотрудников?"
    assert usage.prompt_tokens == 7 and usage.completion_tokens == 3


@pytest.mark.asyncio
async def test_streaming_uncited_answer_is_replaced_with_refusal() -> None:
    services = StubServices("Факт без ссылки.")
    pipeline = StubPipeline(services)
    pipeline.generator = type("Generator", (), {
        "messages": lambda *args: ("system", "user")
    })()

    class StreamingLLM:
        async def stream(self, *args, usage_sink=None):
            yield "Факт без ссылки."

    pipeline.llm = StreamingLLM()
    events = [event async for event in pipeline.stream("u", "s", "q", ["employee"])]
    assert events[-1]["data"]["status"] == "not_found"
    replace_events = [event for event in events if event["event"] == "replace"]
    assert "нет достаточной информации" in replace_events[-1]["data"]["text"]


@pytest.mark.asyncio
async def test_streaming_usage_includes_rewrite_and_generation() -> None:
    services = StubServices("Подтверждённый ответ [1].")
    pipeline = StubPipeline(services)
    pipeline.generator = type("Generator", (), {"messages": lambda *args: ("system", "user")})()

    class StreamingLLM:
        async def stream(self, *args, usage_sink=None):
            usage_sink.update({"prompt_tokens": 11, "completion_tokens": 5})
            yield "Подтверждённый ответ [1]."

    pipeline.llm = StreamingLLM()
    events = [event async for event in pipeline.stream("u", "s", "q", ["employee"])]
    assert events[-1]["data"]["status"] == "answered"
    usage = services.repository.saved["token_usage"]
    assert usage["prompt_tokens"] == 18
    assert usage["completion_tokens"] == 8
    assert usage["rewrite_prompt_tokens"] == 7
    assert usage["generation_prompt_tokens"] == 11


def test_multi_document_recall_requires_every_document() -> None:
    recall, rr = retrieval_metrics(["a.md", "other.md", "b.md"], ["a.md", "b.md"])
    assert recall is True and rr == 1
    recall, rr = retrieval_metrics(["a.md", "other.md", "other2.md"], ["a.md", "b.md"])
    assert recall is False and rr == 1
    assert retrieval_metrics(["b.md"], ["a.md", "b.md"])[1] == 1


def test_demo_roles_cannot_be_elevated() -> None:
    assert resolve_web_roles(None, ["employee"]) == ["employee"]
    assert resolve_web_roles(["employee"], ["employee"]) == ["employee"]
    with pytest.raises(HTTPException) as error:
        resolve_web_roles(["admin"], ["employee"])
    assert error.value.status_code == 403
