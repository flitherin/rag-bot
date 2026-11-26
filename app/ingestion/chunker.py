from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

from app.config.settings import Settings
from app.core.models import Chunk, DocumentBlock, ParsedDocument
from app.retrieval.vector_store import allowed_roles

try:
    import tiktoken
except ImportError:  # Allows parser unit tests without the optional runtime dependency.
    tiktoken = None  # type: ignore[assignment]


class TokenCounter:
    def __init__(self, encoding_name: str) -> None:
        self._encoding = tiktoken.get_encoding(encoding_name) if tiktoken else None

    def count(self, text: str) -> int:
        if self._encoding:
            return len(self._encoding.encode(text, disallowed_special=()))
        return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def split_sentences(text: str) -> list[str]:
    """Split conservatively, preserving common abbreviations and decimal numbers."""
    normalized = re.sub(r"\s*\n\s*", " ", text).strip()
    if not normalized:
        return []
    pattern = r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9«\"(\[])"
    parts = re.split(pattern, normalized)
    return [part.strip() for part in parts if part.strip()]


def merge_short_sentences(sentences: list[str], counter: TokenCounter, max_tokens: int) -> list[str]:
    units: list[str] = []
    for sentence in sentences:
        if units and counter.count(units[-1] + " " + sentence) <= max_tokens:
            units[-1] += " " + sentence
        else:
            units.append(sentence)
    return units


def split_oversized_sentence(text: str, counter: TokenCounter, max_tokens: int) -> list[str]:
    """Last resort for a single huge sentence: split only at whitespace boundaries."""
    words = text.split()
    units: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and counter.count(candidate) > max_tokens:
            units.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        units.append(" ".join(current))
    return units


def block_units(block: DocumentBlock, counter: TokenCounter, max_tokens: int) -> list[str]:
    if block.kind in {"heading", "table", "list_item"}:
        return [block.text]
    sentences = split_sentences(block.text)
    result: list[str] = []
    for sentence in sentences:
        if counter.count(sentence) <= max_tokens:
            result.append(sentence)
        else:
            result.extend(split_oversized_sentence(sentence, counter, max_tokens))
    return merge_short_sentences(result, counter, max_tokens)


class StructuralChunker:
    def __init__(self, settings: Settings) -> None:
        self.min_tokens = settings.chunk_min_tokens
        self.max_tokens = settings.chunk_max_tokens
        self.overlap_tokens = max(1, int(self.max_tokens * settings.chunk_overlap_ratio))
        self.counter = TokenCounter(settings.token_encoding)

    def chunk(
        self,
        document: ParsedDocument,
        *,
        doc_id: str,
        version: str,
        access_roles: list[str],
        tags: list[str],
    ) -> list[Chunk]:
        groups = self._make_groups(document.blocks)
        if self.overlap_tokens:
            groups = self._add_overlap(groups)
        for group in groups:
            text = self._format_group(group)
            if self.counter.count(text) > self.max_tokens:
                kinds = {block.kind for block in group}
                if "table" in kinds:
                    raise ValueError(
                        f"Table in {document.filename} section {group[0].section!r} exceeds "
                        f"CHUNK_MAX_TOKENS={self.max_tokens}; split the table at row boundaries in the source"
                    )
                raise ValueError(f"Chunk in {document.filename} exceeds CHUNK_MAX_TOKENS={self.max_tokens}")
        chunks: list[Chunk] = []
        for ordinal, group in enumerate(groups):
            first = group[0]
            text = self._format_group(group)
            stable_id = str(uuid.UUID(hashlib.sha256(
                f"{doc_id}:{version}:{ordinal}:{text}".encode()
            ).hexdigest()[:32]))
            pages = [block.page for block in group if block.page is not None]
            chunks.append(Chunk(
                id=stable_id,
                doc_id=doc_id,
                filename=document.filename,
                doc_type=Path(document.filename).suffix.lower().lstrip("."),
                section=first.section,
                page=min(pages) if pages else None,
                text=text,
                token_count=self.counter.count(text),
                ordinal=ordinal,
                version=version,
                access_roles=access_roles or ["all"],
                tags=tags,
            ))
        return chunks

    def _make_groups(self, blocks: list[DocumentBlock]) -> list[list[DocumentBlock]]:
        groups: list[list[DocumentBlock]] = []
        current: list[DocumentBlock] = []
        current_tokens = 0
        section = ""
        for block in blocks:
            if block.kind == "heading":
                if current:
                    groups.append(current)
                    current = []
                    current_tokens = 0
                section = block.section
                current = [block]
                current_tokens = self.counter.count(block.text)
                continue
            if section != block.section and current:
                groups.append(current)
                current = []
                current_tokens = 0
            section = block.section
            for text in block_units(block, self.counter, self.max_tokens):
                unit = block.model_copy(update={"text": text})
                tokens = self.counter.count(text)
                separator = 1 if current else 0
                crosses_page = (current and block.kind == "paragraph" and unit.page is not None
                                and any(item.page is not None and item.page != unit.page for item in current))
                if current and (current_tokens + tokens + separator > self.max_tokens or crosses_page):
                    groups.append(current)
                    current = []
                    current_tokens = 0
                current.append(unit)
                current_tokens += tokens + (1 if len(current) > 1 else 0)
                if tokens >= self.min_tokens or block.kind == "table":
                    groups.append(current)
                    current = []
                    current_tokens = 0
        if current:
            groups.append(current)
        return [group for group in groups if any(item.kind != "heading" for item in group)]

    def _add_overlap(self, groups: list[list[DocumentBlock]]) -> list[list[DocumentBlock]]:
        result: list[list[DocumentBlock]] = []
        for index, group in enumerate(groups):
            new_group = list(group)
            if index:
                previous = groups[index - 1]
                if previous[0].section == group[0].section:
                    overlap: list[DocumentBlock] = []
                    tokens = 0
                    for block in reversed(previous):
                        if block.kind in {"heading", "table"}:
                            continue
                        block_tokens = self.counter.count(block.text)
                        if overlap and tokens + block_tokens > self.overlap_tokens:
                            break
                        if block_tokens <= self.overlap_tokens:
                            overlap.insert(0, block)
                            tokens += block_tokens
                    existing = {(item.text, item.page) for item in new_group}
                    overlap = [item for item in overlap if (item.text, item.page) not in existing]
                    if overlap:
                        candidate = overlap + new_group
                        if self.counter.count(self._format_group(candidate)) <= self.max_tokens:
                            new_group = candidate
            result.append(new_group)
        return result

    @staticmethod
    def _format_group(group: list[DocumentBlock]) -> str:
        lines: list[str] = []
        for block in group:
            if block.kind == "list_item" and not re.match(r"^(?:[-*+] |\d+[.)] )", block.text):
                lines.append("- " + block.text)
            else:
                lines.append(block.text)
        return "\n".join(lines)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def document_id(relative_path: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "company-rag:" + relative_path.replace("\\", "/")))


class AccessConfig:
    """Optional access.json mapping relative document paths to roles and tags."""

    def __init__(self, docs_dir: Path) -> None:
        self.path = docs_dir / "access.json"
        self.data: dict[str, dict[str, list[str]]] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.data = raw.get("documents", raw)

    def for_file(self, relative_path: str) -> tuple[list[str], list[str]]:
        entry = self.data.get(relative_path.replace("\\", "/"), self.data.get("*", {}))
        requested_roles = entry.get("roles", ["all"])
        if not isinstance(requested_roles, list) or not requested_roles or any(
            not isinstance(role, str) or not role.strip() for role in requested_roles
        ):
            raise ValueError(f"Invalid roles for {relative_path}: expected a non-empty list of role names")
        if "admin" in requested_roles:
            raise ValueError("admin is a superuser role and cannot be used as a document ACL tag")
        roles = sorted(allowed_roles(requested_roles))
        tags = sorted(set(entry.get("tags", [])))
        if not all(isinstance(tag, str) for tag in tags):
            raise ValueError(f"Invalid tags for {relative_path}: expected strings")
        return roles, tags
