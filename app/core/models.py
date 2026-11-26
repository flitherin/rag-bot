from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentBlock(BaseModel):
    text: str
    kind: Literal["heading", "paragraph", "list_item", "table"] = "paragraph"
    heading_level: int | None = None
    section: str = ""
    page: int | None = Field(default=None, ge=1)


class ParsedDocument(BaseModel):
    path: str
    filename: str
    blocks: list[DocumentBlock]


class Chunk(BaseModel):
    id: str
    doc_id: str
    filename: str
    doc_type: str
    section: str
    page: int | None = None
    text: str
    token_count: int
    ordinal: int
    indexed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: str
    access_roles: list[str] = Field(default_factory=lambda: ["all"])
    tags: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rrf_score: float = 0.0
    dense_score: float | None = None
    sparse_score: float | None = None


class QueryResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    candidate_chunks: list[RetrievedChunk] = Field(default_factory=list, exclude=True)
    best_score: float | None = None
    below_threshold: bool = False


class AnswerSource(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    filename: str
    section: str
    page: int | None = None
    score: float


class AskResponse(BaseModel):
    query_id: str
    answer: str
    status: Literal["answered", "not_found", "error"]
    sources: list[AnswerSource] = Field(default_factory=list)
    rewritten_query: str
    timings_ms: dict[str, float] = Field(default_factory=dict)


class IngestResult(BaseModel):
    indexed: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    chunks: int = 0
    errors: dict[str, str] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMResult(BaseModel):
    text: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
