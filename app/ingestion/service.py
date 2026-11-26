from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

from app.config.settings import Settings
from app.core.models import IngestResult
from app.db.models import DocumentRecord
from app.db.repository import Repository
from app.ingestion.chunker import (
    AccessConfig,
    StructuralChunker,
    document_id,
    file_sha256,
)
from app.ingestion.parsers import SUPPORTED_SUFFIXES, ParserRegistry
from app.retrieval.embeddings import Embedder
from app.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, settings: Settings, repository: Repository, embedder: Embedder,
                 vector_store: QdrantVectorStore) -> None:
        self.settings = settings
        self.repository = repository
        self.embedder = embedder
        self.vector_store = vector_store
        self.parser = ParserRegistry(pdf_heading_size_ratio=settings.pdf_heading_size_ratio,
                                     pdf_heading_max_chars=settings.pdf_heading_max_chars)
        self.chunker = StructuralChunker(settings)

    def collect_files(self, target: Path | None = None) -> list[Path]:
        target = (target or self.settings.docs_dir).resolve()
        if target.is_file():
            return [target] if target.suffix.lower() in SUPPORTED_SUFFIXES else []
        if not target.is_dir():
            raise FileNotFoundError(f"Path does not exist: {target}")
        return sorted(path for path in target.rglob("*")
                      if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES)

    async def ingest(self, target: Path | None = None, *, remove_missing: bool = True) -> IngestResult:
        root = self.settings.docs_dir.resolve()
        target = (target or root).resolve()
        is_root_scan = target == root
        if remove_missing and not is_root_scan:
            raise ValueError("remove_missing requires a full document-root scan")
        files = self.collect_files(target)
        access = AccessConfig(root)
        result = IngestResult()
        relative_paths = {self._relative_path(path, root) for path in files}
        failed_paths: set[str] = set()
        for path in files:
            relative_path = self._relative_path(path, root)
            try:
                outcome, count = await self._ingest_file(path, relative_path, access)
                getattr(result, outcome).append(relative_path)
                result.chunks += count
            except Exception as exc:
                logger.exception("Failed to ingest %s", relative_path)
                result.errors[relative_path] = str(exc)
                failed_paths.add(relative_path)
        if remove_missing:
            # A file that failed parsing/embedding may still have a valid previous index; never delete it implicitly.
            stale_paths = await self.repository.list_document_paths() - relative_paths - failed_paths
            for relative_path in sorted(stale_paths):
                doc_id = document_id(relative_path)
                await self.vector_store.delete_document(doc_id)
                await self.repository.delete_document(doc_id)
                result.deleted.append(relative_path)
        return result

    async def _ingest_file(self, path: Path, relative_path: str, access: AccessConfig) -> tuple[str, int]:
        digest = file_sha256(path)
        doc_id = document_id(relative_path)
        existing = await self.repository.get_document(relative_path)
        roles, tags = access.for_file(relative_path)
        unchanged_acl = bool(existing and set(existing.access_roles) == set(roles) and set(existing.tags) == set(tags))
        if existing and existing.content_hash == digest and unchanged_acl:
            vector_count = await self.vector_store.document_chunk_count(doc_id)
            if vector_count == existing.chunk_count:
                return "skipped", 0
            logger.warning("Reindexing %s: vector/SQLite chunk count mismatch (%d != %d)",
                           relative_path, vector_count, existing.chunk_count)
        parsed = self.parser.parse(path)
        version = digest[:12]
        chunks = self.chunker.chunk(parsed, doc_id=doc_id, version=version, access_roles=roles, tags=tags)
        if not chunks:
            raise ValueError("No chunks produced from document")
        vectors = await self.embedder.embed_documents([chunk.text for chunk in chunks])
        # Qdrant is replaced first; stale vectors are removed during replacement. SQLite then becomes the metadata source.
        await self.vector_store.replace_document(doc_id, chunks, vectors)
        document = DocumentRecord(
            doc_id=doc_id,
            path=relative_path,
            filename=path.name,
            content_hash=digest,
            version=version,
            doc_type=path.suffix.lower().lstrip("."),
            access_roles=roles,
            tags=tags,
            chunk_count=len(chunks),
            indexed_at=datetime.now(UTC),
        )
        await self.repository.replace_document(document, chunks)
        logger.info("Indexed %s: %d chunks", relative_path, len(chunks))
        return "indexed", len(chunks)

    @staticmethod
    def _relative_path(path: Path, root: Path) -> str:
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError:
            return path.resolve().name
