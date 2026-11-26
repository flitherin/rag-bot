from __future__ import annotations

import asyncio
import math

from app.config.settings import Settings
from app.core.models import Chunk, QueryResult, RetrievedChunk
from app.db.repository import Repository
from app.retrieval.embeddings import Embedder
from app.retrieval.sparse import BM25, LexicalDocument, reciprocal_rank_fusion, tokenize
from app.retrieval.vector_store import QdrantVectorStore, allowed_roles


class HybridRetriever:
    def __init__(self, settings: Settings, embedder: Embedder, vector_store: QdrantVectorStore,
                 repository: Repository) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.repository = repository
        self._reranker = None

    async def search(self, query: str, *, roles: list[str], doc_types: list[str] | None = None) -> QueryResult:
        vector = await self.embedder.embed_query(query)
        dense_task = self.vector_store.search(
            vector, limit=self.settings.retrieval_candidate_k, roles=roles, doc_types=doc_types
        )
        chunks_task = self.repository.all_chunks()
        dense, all_chunks = await asyncio.gather(dense_task, chunks_task)
        if not all_chunks:
            return QueryResult(query=query, chunks=[], candidate_chunks=[], best_score=None, below_threshold=True)
        visible = self._visible_chunks(all_chunks, roles, doc_types)
        chunk_map = {chunk.id: chunk for chunk in visible}
        dense = [(chunk_id, score) for chunk_id, score in dense if chunk_id in chunk_map]
        lexical_documents = [LexicalDocument(id=chunk.id, tokens=tuple(tokenize(chunk.text))) for chunk in visible]
        sparse = BM25(lexical_documents, self.settings.bm25_k1, self.settings.bm25_b).search(
            query, self.settings.retrieval_candidate_k
        )
        fused = reciprocal_rank_fusion([dense, sparse], k=self.settings.rrf_k,
                                       limit=self.settings.retrieval_candidate_k)
        dense_scores = dict(dense)
        sparse_scores = dict(sparse)
        candidates = [RetrievedChunk(
            chunk=chunk_map[chunk_id],
            score=rrf_score / (2.0 / (self.settings.rrf_k + 1)),
            rrf_score=rrf_score,
            dense_score=dense_scores.get(chunk_id),
            sparse_score=sparse_scores.get(chunk_id),
        ) for chunk_id, rrf_score in fused if chunk_id in chunk_map]
        best_score: float | None = None
        if not candidates:
            below_threshold = True
        elif self.settings.reranker_enabled:
            candidates = await self._rerank(query, candidates)
            best_score = candidates[0].score
            below_threshold = best_score < self.settings.reranker_threshold
        else:
            best_score = candidates[0].score if candidates else None
            best_dense = max((item.dense_score or 0.0) for item in candidates) if candidates else 0.0
            best_sparse = max((item.sparse_score or 0.0) for item in candidates) if candidates else 0.0
            below_threshold = (
                best_dense < self.settings.relevance_threshold
                and best_sparse < self.settings.sparse_relevance_threshold
            )
        return QueryResult(query=query, chunks=candidates[:self.settings.retrieval_top_n],
                           candidate_chunks=candidates, best_score=best_score, below_threshold=below_threshold)

    @staticmethod
    def _visible_chunks(chunks: list[Chunk], roles: list[str], doc_types: list[str] | None) -> list[Chunk]:
        permitted_roles = set(allowed_roles(roles))
        is_admin = "admin" in permitted_roles
        allowed_types = set(doc_types or [])
        return [
            chunk for chunk in chunks
            if (is_admin or permitted_roles.intersection(chunk.access_roles))
            and (not allowed_types or chunk.doc_type in allowed_types)
        ]

    async def _rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        scores = await asyncio.to_thread(self._predict_reranker, query, [item.chunk.text for item in candidates])
        reranked = [item.model_copy(update={"score": float(score)}) for item, score in zip(candidates, scores)]
        return sorted(reranked, key=lambda item: (-item.score, item.chunk.id))

    def _predict_reranker(self, query: str, texts: list[str]) -> list[float]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.settings.reranker_model, device=self.settings.reranker_device)
        assert self._reranker is not None
        raw_scores = self._reranker.predict([[query, text] for text in texts], show_progress_bar=False)
        # bge-reranker-v2-m3 returns logits; sigmoid maps them to a configurable 0..1 relevance score.
        return [1.0 / (1.0 + math.exp(-float(score))) if score >= 0
                else math.exp(float(score)) / (1.0 + math.exp(float(score))) for score in raw_scores]
