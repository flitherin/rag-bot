import pytest
from pydantic import ValidationError

from app.config.settings import Settings


def test_chunk_max_must_be_at_least_min() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_min_tokens=500, chunk_max_tokens=400)


def test_paths_and_database_url(tmp_path) -> None:
    settings = Settings(sqlite_path=tmp_path / "db.sqlite", llm_api_key="test")
    assert settings.database_url.startswith("sqlite+aiosqlite:///")
    assert settings.sqlite_path.is_absolute()
