from io import BytesIO
from zipfile import ZipFile
from xml.sax.saxutils import escape

def import_resume(data, kind):
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("File too large")
    if kind == "docx":
        from docx import Document
        with ZipFile(BytesIO(data)) as archive:
            if len(archive.infolist()) > 1000 or sum(i.file_size for i in archive.infolist()) > 20 * 1024 * 1024:
                raise ValueError("Document exceeds limits")
        doc = Document(BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(lines)
    elif kind == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 30:
            raise ValueError("Encrypted or oversized PDF")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError("Unsupported format")
    if not text.strip() or len(text) > 100000:
        raise ValueError("No usable text or document too long")
    return text

def export_pdf(text):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
    out = BytesIO()
    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        line = "".join(c for c in line if ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF)
        if line.strip():
            heading = line.startswith("#")
            story.extend([Paragraph(escape(line.lstrip("# ").strip() if heading else line), styles["Heading2" if heading else "BodyText"]), Spacer(1, 4)])
    SimpleDocTemplate(out, pagesize=A4).build(story or [Paragraph("Resume", styles["Title"])])
    return out.getvalue()
