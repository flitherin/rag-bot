"""Generate binary sample documents with a Unicode-capable font."""
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
if not font_path.exists():
    raise SystemExit("Install DejaVu Sans or edit font_path in scripts/generate_samples.py")
pdfmetrics.registerFont(TTFont("SampleUnicode", str(font_path)))

pdf_path = DOCS / "internal_contacts.pdf"
pdf = canvas.Canvas(str(pdf_path), pagesize=A4)
width, height = A4
pages = [
    (
        "Справочник внутренней поддержки",
        [
            "Версия 1.0 от 10 января 2026 года.",
            "Общие вопросы: HR, hr@example.test, внутренний номер 1101.",
            "Рабочее время HR: с 09:00 до 18:00 по Москве в рабочие дни.",
            "Техническая поддержка: support.example.test, внутренний номер 2200.",
            "Заявка на технику регистрируется через портал IT Service Desk.",
            "Срочные инциденты безопасности: внутренний номер 2222.",
        ],
    ),
    (
        "Замещение и эскалация",
        [
            "Если основной специалист недоступен, обращение принимает дежурный.",
            "Для HR используется общий адрес hr@example.test.",
            "Для IT создаётся заявка на портале support.example.test.",
            "Эскалация руководителю службы выполняется после истечения SLA.",
            "Не направляйте пароли и персональные данные в общие обращения.",
        ],
    ),
]
for number, (title, lines) in enumerate(pages, start=1):
    pdf.setFont("SampleUnicode", 16)
    pdf.drawString(50, height - 55, title)
    pdf.setFont("SampleUnicode", 10)
    y = height - 95
    for line in lines:
        pdf.drawString(50, y, line)
        y -= 24
    pdf.setFont("SampleUnicode", 9)
    pdf.drawRightString(width - 45, 30, f"Страница {number}")
    pdf.showPage()
pdf.save()

source = (DOCS / "onboarding.md").read_text(encoding="utf-8")
doc = Document()
for line in source.splitlines():
    stripped = line.strip()
    if not stripped:
        continue
    if stripped.startswith("# "):
        doc.add_heading(stripped[2:], level=1)
    elif stripped.startswith("## "):
        doc.add_heading(stripped[3:], level=2)
    elif stripped.startswith("|") and not set(stripped) <= set("|-: "):
        doc.add_paragraph(stripped)
    else:
        doc.add_paragraph(stripped, style="List Number" if stripped[:2] in {"1.", "2.", "3.", "4.", "5."} else None)
doc.save(DOCS / "onboarding_example.docx")
print(f"Created {pdf_path.name} and onboarding_example.docx")
