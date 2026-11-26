
import pytest

from app.config.settings import Settings
from app.core.models import DocumentBlock, ParsedDocument
from app.ingestion.chunker import StructuralChunker, TokenCounter, split_sentences


def make_settings() -> Settings:
    return Settings(
        app_env="test", chunk_min_tokens=32, chunk_max_tokens=100,
        chunk_overlap_ratio=0.1, llm_api_key="test", ingest_api_key="test"
    )


def document(blocks: list[DocumentBlock]) -> ParsedDocument:
    return ParsedDocument(path="/tmp/example.md", filename="example.md", blocks=blocks)


def test_chunker_respects_max_tokens_and_keeps_tables_whole() -> None:
    table = DocumentBlock(text="| A | B |\n| --- | --- |\n| " + " ".join(["value"] * 80) + " | end |", kind="table", section="Rules")
    parsed = document([
        DocumentBlock(text="Rules", kind="heading", heading_level=1, section="Rules"),
        DocumentBlock(text="This is a sufficiently long paragraph " * 30, section="Rules"),
        table,
    ])
    chunks = StructuralChunker(make_settings()).chunk(parsed, doc_id="doc", version="v1", access_roles=["all"], tags=[])
    assert chunks
    assert all(chunk.token_count <= 100 for chunk in chunks)
    assert any(chunk.text == table.text for chunk in chunks)

    oversized = table.model_copy(update={"text": table.text + " " + "overflow " * 60})
    with pytest.raises(ValueError, match="Table"):
        StructuralChunker(make_settings()).chunk(
            document([oversized]), doc_id="doc", version="v1", access_roles=["all"], tags=[]
        )


def test_overlap_stays_inside_same_section() -> None:
    parsed = document([
        DocumentBlock(text="First", kind="heading", section="First"),
        DocumentBlock(text="Alpha beta gamma delta epsilon zeta eta theta. " * 8, section="First"),
        DocumentBlock(text="Second", kind="heading", section="Second"),
        DocumentBlock(text="Completely unrelated information in another section.", section="Second"),
    ])
    chunks = StructuralChunker(make_settings()).chunk(parsed, doc_id="doc", version="v1", access_roles=["all"], tags=[])
    second = next(chunk for chunk in chunks if chunk.section == "Second")
    assert "Alpha beta" not in second.text


def test_sentence_splitter_does_not_split_decimals() -> None:
    text = "Цена составляет 4.5 тысячи рублей. Оплата производится авансом!"
    assert split_sentences(text) == ["Цена составляет 4.5 тысячи рублей.", "Оплата производится авансом!"]


def test_chunk_metadata_and_complete_sentences() -> None:
    parsed = document([
        DocumentBlock(text="Policy", kind="heading", section="Policy"),
        DocumentBlock(text="First complete sentence. Second complete sentence. Third complete sentence.", page=3, section="Policy"),
    ])
    chunk = StructuralChunker(make_settings()).chunk(parsed, doc_id="d", version="abc123", access_roles=["employee"], tags=["hr"])[0]
    assert chunk.page == 3
    assert chunk.section == "Policy"
    assert chunk.version == "abc123"
    assert chunk.access_roles == ["employee"]
    assert chunk.text.endswith("sentence.")


def test_token_counter_fallback_counts_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = TokenCounter("cl100k_base")
    counter._encoding = None
    assert counter.count("Один два, три!") == 5
