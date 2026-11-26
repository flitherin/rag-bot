from pathlib import Path

from app.ingestion.chunker import document_id, file_sha256
from app.ingestion.parsers import (
    DOCXParser,
    HTMLParser,
    MarkdownParser,
    ParserRegistry,
    PDFParser,
)


def test_markdown_preserves_headings_lists_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "policy.md"
    path.write_text("# Main\nText.\n## Details\n- One\n| A | B |\n| --- | --- |\n| 1 | 2 |\n", encoding="utf-8")
    parsed = MarkdownParser().parse(path)
    assert [block.kind for block in parsed.blocks] == ["heading", "paragraph", "heading", "list_item", "table"]
    assert parsed.blocks[-1].section == "Main — Details"
    assert parsed.blocks[-1].text == "| A | B |\n| 1 | 2 |"


def test_html_table_becomes_markdown(tmp_path: Path) -> None:
    path = tmp_path / "policy.html"
    path.write_text("<h1>Security</h1><table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>", encoding="utf-8")
    parsed = HTMLParser().parse(path)
    assert parsed.blocks[-1].kind == "table"
    assert "| A | B |" in parsed.blocks[-1].text
    assert "| 1 | 2 |" in parsed.blocks[-1].text


def test_docx_parser_preserves_heading(tmp_path: Path) -> None:
    from docx import Document
    path = tmp_path / "sample.docx"
    document = Document()
    document.add_heading("Onboarding", level=1)
    document.add_paragraph("First day instructions.")
    document.save(path)
    parsed = DOCXParser().parse(path)
    assert parsed.blocks[0].kind == "heading"
    assert parsed.blocks[1].section == "Onboarding"


def test_pdf_parser_keeps_page_numbers(tmp_path: Path) -> None:
    import pymupdf
    path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Company policy")
    page = pdf.new_page()
    page.insert_text((72, 72), "Second page content")
    pdf.save(path)
    pdf.close()
    parsed = PDFParser().parse(path)
    assert [block.page for block in parsed.blocks] == [1, 2]


def test_registry_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "bad.exe"
    path.write_bytes(b"no")
    try:
        ParserRegistry().parse(path)
    except ValueError as error:
        assert "Unsupported" in str(error)
    else:
        raise AssertionError("Unsupported format must fail")


def test_ids_are_stable_and_hash_changes(tmp_path: Path) -> None:
    path = tmp_path / "doc.txt"
    path.write_text("first", encoding="utf-8")
    initial = file_sha256(path)
    path.write_text("second", encoding="utf-8")
    assert file_sha256(path) != initial
    assert document_id("folder/a.md") == document_id("folder/a.md")
    assert document_id("a.md") != document_id("b.md")
