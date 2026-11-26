from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, Literal

from app.core.models import DocumentBlock, ParsedDocument

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


class SectionTracker:
    def __init__(self, fallback: str) -> None:
        self.fallback = fallback
        self.headings: dict[int, str] = {}

    @property
    def current(self) -> str:
        return " — ".join(self.headings[key] for key in sorted(self.headings)) or self.fallback

    def heading(self, title: str, level: int) -> DocumentBlock:
        level = max(1, min(level, 6))
        previous_levels = sorted(self.headings)
        if previous_levels and level > previous_levels[-1] + 1:
            # TXT/DOCX and generated PDF may skip levels; normalize them without inventing parents.
            level = previous_levels[-1] + 1
        self.headings[level] = title
        for key in list(self.headings):
            if key > level:
                del self.headings[key]
        return DocumentBlock(text=title, kind="heading", heading_level=level, section=self.current)


class DocumentParser(ABC):
    suffixes: ClassVar[set[str]]

    @abstractmethod
    def parse(self, path: Path) -> ParsedDocument:
        raise NotImplementedError


def clean_text(value: str) -> str:
    return re.sub(r"[\t\r\f\v ]+", " ", value).strip()


def markdown_table(rows: Iterable[Iterable[object]]) -> str:
    normalized = [[clean_text(str(cell or "")) for cell in row] for row in rows]
    normalized = [row for row in normalized if any(row)]
    if not normalized:
        return ""
    width = max(len(row) for row in normalized)
    normalized = [row + [""] * (width - len(row)) for row in normalized]
    header = normalized[0]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    lines = [line.replace("\n", "<br>") for line in lines]
    return "\n".join(lines)


class PlainTextParser(DocumentParser):
    suffixes: ClassVar[set[str]] = {".txt"}

    def parse(self, path: Path) -> ParsedDocument:
        text = path.read_text(encoding="utf-8-sig")
        return _parse_plain_lines(path, text)


class MarkdownParser(DocumentParser):
    suffixes: ClassVar[set[str]] = {".md"}

    def parse(self, path: Path) -> ParsedDocument:
        text = path.read_text(encoding="utf-8-sig")
        return _parse_plain_lines(path, text, markdown=True)


def _parse_plain_lines(path: Path, text: str, markdown: bool = False) -> ParsedDocument:
    tracker = SectionTracker(path.stem)
    blocks: list[DocumentBlock] = []
    paragraph: list[str] = []
    table_lines: list[str] = []
    in_code = False

    def flush() -> None:
        if paragraph:
            value = clean_text(" ".join(paragraph))
            if value:
                blocks.append(DocumentBlock(text=value, section=tracker.current))
            paragraph.clear()

    def flush_table() -> None:
        if table_lines:
            blocks.append(DocumentBlock(text="\n".join(table_lines), kind="table", section=tracker.current))
            table_lines.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            flush_table()
            flush()
            in_code = not in_code
            continue
        if not line:
            flush_table()
            flush()
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line) if markdown else None
        if heading:
            flush_table()
            flush()
            blocks.append(tracker.heading(clean_text(heading.group(2)), len(heading.group(1))))
        elif line.startswith("|") and line.endswith("|"):
            flush()
            rows = [part.strip() for part in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows):
                table_lines.append(line)
        elif re.match(r"^(?:[-*+] |\d+[.)] )", line):
            flush_table()
            flush()
            blocks.append(DocumentBlock(text=line, kind="list_item", section=tracker.current))
        elif in_code:
            flush_table()
            paragraph.append(line)
        else:
            flush_table()
            paragraph.append(line)
    flush_table()
    flush()
    return ParsedDocument(path=str(path), filename=path.name, blocks=blocks)


class HTMLParser(DocumentParser):
    suffixes: ClassVar[set[str]] = {".html", ".htm"}

    def parse(self, path: Path) -> ParsedDocument:
        from bs4 import BeautifulSoup, Tag

        soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        root = soup.body or soup
        tracker = SectionTracker(path.stem)
        blocks: list[DocumentBlock] = []
        tag_names = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "pre"}
        for element in root.find_all(tag_names):
            if any(isinstance(parent, Tag) and parent.name in tag_names for parent in element.parents):
                continue
            if element.name.startswith("h"):
                title = clean_text(element.get_text(" ", strip=True))
                if title:
                    blocks.append(tracker.heading(title, int(element.name[1])))
                continue
            if element.name == "table":
                rows = [[cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
                        for row in element.find_all("tr")]
                value = markdown_table(rows)
                kind: Literal["table", "list_item", "paragraph"] = "table"
            else:
                value = clean_text(element.get_text(" ", strip=True))
                kind = "list_item" if element.name == "li" else "paragraph"
            if value:
                blocks.append(DocumentBlock(text=value, kind=kind, section=tracker.current))
        return ParsedDocument(path=str(path), filename=path.name, blocks=blocks)


class DOCXParser(DocumentParser):
    suffixes: ClassVar[set[str]] = {".docx"}

    def parse(self, path: Path) -> ParsedDocument:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = Document(str(path))
        tracker = SectionTracker(path.stem)
        blocks: list[DocumentBlock] = []
        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                value = clean_text(paragraph.text)
                if not value:
                    continue
                style = paragraph.style.name if paragraph.style else ""
                heading = re.match(r"(?:Heading|Заголовок)\s*([1-6])", style, re.IGNORECASE)
                if heading:
                    blocks.append(tracker.heading(value, int(heading.group(1))))
                    continue
                is_list = style.lower().startswith(("list", "список")) or child.xpath("./w:pPr/w:numPr")
                blocks.append(DocumentBlock(text=value, kind="list_item" if is_list else "paragraph", section=tracker.current))
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                value = markdown_table([[cell.text for cell in row.cells] for row in table.rows])
                if value:
                    blocks.append(DocumentBlock(text=value, kind="table", section=tracker.current))
        return ParsedDocument(path=str(path), filename=path.name, blocks=blocks)


class PDFParser(DocumentParser):
    suffixes: ClassVar[set[str]] = {".pdf"}

    def __init__(self, heading_size_ratio: float = 1.12, heading_max_chars: int = 160) -> None:
        self.heading_size_ratio = heading_size_ratio
        self.heading_max_chars = heading_max_chars

    def parse(self, path: Path) -> ParsedDocument:
        import pymupdf

        pdf = pymupdf.open(str(path))
        tracker = SectionTracker(path.stem)
        blocks: list[DocumentBlock] = []
        try:
            raw_pages = [pdf[page_index].get_text("dict") for page_index in range(len(pdf))]
            pages = [_sorted_pdf_page(page) for page in raw_pages]
            sizes = [round(span["size"], 1) for page in pages for block in page["blocks"]
                     if "lines" in block for line in block["lines"] for span in line["spans"]
                     if clean_text(span["text"])]
            body_size = Counter(sizes).most_common(1)[0][0] if sizes else 11.0
            for page_number, page_data in enumerate(pages, start=1):
                for raw_block in page_data["blocks"]:
                    if "lines" not in raw_block:
                        continue
                    for line in raw_block["lines"]:
                        value = clean_text("".join(span["text"] for span in line["spans"]))
                        if not value:
                            continue
                        size = max((span["size"] for span in line["spans"]), default=body_size)
                        bold = any(span.get("flags", 0) & 16 for span in line["spans"])
                        is_short = len(value) <= self.heading_max_chars and not value.endswith((".", ";", ","))
                        is_numbered = bool(re.match(r"^(?:\d+(?:\.\d+)*[.)]?|Приложение\s+\w+)\s+", value))
                        if size >= body_size * self.heading_size_ratio and is_short or bold and is_short and is_numbered:
                            level = 1 if size >= body_size * 1.35 else 2
                            block = tracker.heading(value, level)
                        else:
                            block = DocumentBlock(text=value, section=tracker.current)
                        block.page = page_number
                        blocks.append(block)
        finally:
            pdf.close()
        return _merge_pdf_lines(ParsedDocument(path=str(path), filename=path.name, blocks=blocks))


def _sorted_pdf_page(page: dict) -> dict:
    """Use geometric top-to-bottom reading order rather than PDF object insertion order."""
    blocks = [block for block in page.get("blocks", []) if "lines" in block]
    blocks.sort(key=lambda block: (round(block["bbox"][1], 1), round(block["bbox"][0], 1)))
    return {**page, "blocks": blocks}


def _merge_pdf_lines(document: ParsedDocument) -> ParsedDocument:
    """Join physical PDF lines without joining lists or crossing sections/pages."""
    merged: list[DocumentBlock] = []
    for block in document.blocks:
        is_page_number = bool(re.fullmatch(r"(?:Страница|Page)\s+\d+(?:\s+из\s+\d+)?", block.text, re.IGNORECASE))
        if is_page_number:
            continue
        is_list = bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", block.text))
        block.kind = "list_item" if is_list else block.kind
        if (merged and block.kind == "paragraph" and merged[-1].kind == "paragraph"
                and merged[-1].section == block.section and merged[-1].page == block.page):
            merged[-1].text = clean_text(merged[-1].text + " " + block.text)
        else:
            merged.append(block.model_copy(deep=True))
    return ParsedDocument(path=document.path, filename=document.filename, blocks=merged)


class ParserRegistry:
    def __init__(self, pdf_heading_size_ratio: float = 1.12, pdf_heading_max_chars: int = 160) -> None:
        parsers: list[DocumentParser] = [
            PDFParser(pdf_heading_size_ratio, pdf_heading_max_chars),
            DOCXParser(), PlainTextParser(), MarkdownParser(), HTMLParser(),
        ]
        self._parsers = {suffix: parser for parser in parsers for suffix in parser.suffixes}

    def parse(self, path: Path) -> ParsedDocument:
        parser = self._parsers.get(path.suffix.lower())
        if parser is None:
            raise ValueError(f"Unsupported document format: {path.suffix}")
        document = parser.parse(path)
        if not any(block.kind != "heading" for block in document.blocks):
            raise ValueError("Document contains no indexable text")
        return document
