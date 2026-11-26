from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.generation.llm import LLMClient


@pytest.mark.asyncio
async def test_openai_v1_complete_maps_content_and_usage() -> None:
    client = LLMClient(Settings(llm_api_key="test", llm_model="test-model"))

    async def create(**kwargs):
        assert kwargs["model"] == "test-model"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded [1]."))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
        )

    client.client.chat.completions.create = create
    result = await client.complete("system", "question")
    assert result.text == "Grounded [1]."
    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 4


@pytest.mark.asyncio
async def test_openai_v1_stream_without_usage_is_supported() -> None:
    client = LLMClient(Settings(llm_api_key="test", llm_stream_include_usage=False))

    async def create(**kwargs):
        assert kwargs["stream"] is True
        assert "stream_options" not in kwargs

        async def chunks():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer"))], usage=None)
            yield SimpleNamespace(choices=[], usage=None)

        return chunks()

    client.client.chat.completions.create = create
    usage = {}
    fragments = [fragment async for fragment in client.stream("system", "user", usage_sink=usage)]
    assert fragments == ["Answer"]
    assert usage == {}
