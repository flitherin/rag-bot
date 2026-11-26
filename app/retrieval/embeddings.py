from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

import numpy as np

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class Embedder:
    """Lazy, thread-offloaded sentence-transformers wrapper."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._lock = asyncio.Lock()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model %s", self.settings.embedding_model)
            self._model = SentenceTransformer(self.settings.embedding_model, device=self.settings.embedding_device)
        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=self.settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        # BGE-M3 retrieval is asymmetric; use its documented document prefix.
        return await self._encode_texts(texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._encode_texts(["Represent this sentence for searching relevant passages: " + text])
        return vectors[0]

    async def _encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        async with self._lock:
            return await asyncio.to_thread(self._encode, texts)

    async def dimension(self) -> int:
        vector = await self.embed_query("dimension check")
        return len(vector)
