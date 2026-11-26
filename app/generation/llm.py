from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from app.config.settings import Settings
from app.core.models import LLMResult, LLMUsage

logger = logging.getLogger(__name__)
RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError)
T = TypeVar("T")


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key or "not-configured",
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    def require_configured(self) -> None:
        if not self.settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY is not configured")

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        self.require_configured()
        extra: dict[str, Any] = {"response_format": {"type": "json_object"}} if json_mode else {}
        request = lambda: self.client.chat.completions.create(
            model=model or self.settings.llm_model,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.settings.llm_max_tokens,
            **extra,
        )
        response = await self._with_retries(request)
        choice = response.choices[0]
        usage = LLMUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        return LLMResult(text=choice.message.content or "", usage=usage)

    async def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        usage_sink: dict[str, int] | None = None,
    ) -> AsyncIterator[str]:
        self.require_configured()
        # Create the stream with retries. Errors during an already-started SSE response are handled by the API.
        async def create_stream():
            request: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                "temperature": self.settings.llm_temperature,
                "max_tokens": max_tokens or self.settings.llm_max_tokens,
                "stream": True,
            }
            if self.settings.llm_stream_include_usage:
                request["stream_options"] = {"include_usage": True}
            return await self.client.chat.completions.create(**request)
        stream = await self._with_retries(create_stream)
        async for chunk in stream:
            if chunk.usage and usage_sink is not None:
                usage_sink["prompt_tokens"] = chunk.usage.prompt_tokens
                usage_sink["completion_tokens"] = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _with_retries(self, operation: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(self.settings.llm_max_retries):
            try:
                return await operation()
            except RETRYABLE:
                if attempt == self.settings.llm_max_retries - 1:
                    raise
                delay = self.settings.llm_retry_backoff_seconds * (2 ** attempt)
                await asyncio.sleep(delay + random.uniform(0, delay * 0.2))
            except APIStatusError as exc:
                if exc.status_code < 500 or attempt == self.settings.llm_max_retries - 1:
                    raise
                delay = self.settings.llm_retry_backoff_seconds * (2 ** attempt)
                await asyncio.sleep(delay + random.uniform(0, delay * 0.2))
        raise RuntimeError("LLM retry loop ended unexpectedly")
