from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    project_root: Path = PROJECT_ROOT
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    sqlite_path: Path = PROJECT_ROOT / "data" / "rag.db"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    ingest_api_key: str = "change-me"
    auto_ingest: bool = True

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "company_knowledge"
    qdrant_timeout_seconds: float = Field(default=30.0, gt=0)

    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = Field(default=16, ge=1)
    embedding_device: str = "cpu"
    token_encoding: str = "cl100k_base"

    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"

    chunk_min_tokens: int = Field(default=400, ge=32)
    chunk_max_tokens: int = Field(default=700, ge=100)
    chunk_overlap_ratio: float = Field(default=0.12, ge=0.10, le=0.15)
    pdf_heading_size_ratio: float = Field(default=1.12, gt=1.0)
    pdf_heading_max_chars: int = Field(default=160, ge=20)

    retrieval_candidate_k: int = Field(default=25, ge=5, le=100)
    retrieval_top_n: int = Field(default=6, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1)
    relevance_threshold: float = Field(default=0.60, ge=-1, le=1)
    sparse_relevance_threshold: float = Field(default=2.0, ge=0)
    reranker_threshold: float = Field(default=0.35, ge=0, le=1)
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=1, le=8)
    llm_retry_backoff_seconds: float = Field(default=1.0, gt=0)
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_stream_include_usage: bool = True
    llm_max_tokens: int = Field(default=700, ge=64)
    rewrite_max_tokens: int = Field(default=120, ge=16)
    judge_model: str | None = None

    history_messages: int = Field(default=6, ge=0, le=50)
    rate_limit_requests: int = Field(default=20, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    responsible_contact: str = "@hr-help"
    telegram_bot_token: str = ""
    telegram_enabled: bool = False
    telegram_admin_ids: str = ""
    web_demo_roles: str = "employee"
    web_demo_user_id: str = "web-demo"

    @field_validator("chunk_max_tokens")
    @classmethod
    def validate_chunk_bounds(cls, value: int, info: object) -> int:
        minimum = getattr(info, "data", {}).get("chunk_min_tokens", 400)
        if value < minimum:
            raise ValueError("CHUNK_MAX_TOKENS must be >= CHUNK_MIN_TOKENS")
        return value

    @model_validator(mode="after")
    def validate_reranker_order(self) -> "Settings":
        if self.retrieval_top_n > self.retrieval_candidate_k:
            raise ValueError("RETRIEVAL_TOP_N must be <= RETRIEVAL_CANDIDATE_K")
        return self

    @model_validator(mode="after")
    def resolve_paths(self) -> "Settings":
        for name in ("project_root", "docs_dir", "sqlite_path", "prompts_dir"):
            value = getattr(self, name)
            if not value.is_absolute():
                setattr(self, name, (PROJECT_ROOT / value).resolve())
        return self

    @property
    def database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.sqlite_path}"

    @property
    def telegram_admins(self) -> set[str]:
        return {item.strip() for item in self.telegram_admin_ids.split(",") if item.strip()}

    @property
    def default_web_roles(self) -> list[str]:
        return [item.strip() for item in self.web_demo_roles.split(",") if item.strip()]

    def ensure_directories(self) -> None:
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
