import logging
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

MAX_UPLOAD = 5 * 1024 * 1024
MAX_DECOMPRESSED = 20 * 1024 * 1024
MAX_TEXT = 100_000


def import_resume(data, kind):
    if not 0 < len(data) <= MAX_UPLOAD:
        raise ValueError("Invalid document size")
    if kind == "docx":
        from docx import Document
        with ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if (len(members) > 1000 or sum(i.file_size for i in members) > MAX_DECOMPRESSED
                    or len({i.filename for i in members}) != len(members)
                    or any(i.flag_bits & 1 for i in members)):
                raise ValueError("Invalid package or document exceeds limits")
        doc = Document(BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(lines)
    elif kind == "pdf":
        from pypdf import PdfReader, apply_configuration
        # Parser diagnostics can quote source objects. Report generic errors at the API.
        logging.getLogger("pypdf").setLevel(logging.CRITICAL + 1)
        with apply_configuration(
            maximum_declared_stream_length=MAX_DECOMPRESSED,
            array_based_stream_maximum_output_length=MAX_DECOMPRESSED,
            stream_decoding_work_maximum_length=MAX_DECOMPRESSED,
            zlib_maximum_output_length=MAX_DECOMPRESSED,
            lzw_maximum_output_length=MAX_DECOMPRESSED,
            run_length_maximum_output_length=MAX_DECOMPRESSED,
            brotli_maximum_output_length=MAX_DECOMPRESSED,
            page_tree_maximum_page_entries=30,
            jbig2dec_binary=None,
        ):
            reader = PdfReader(BytesIO(data), strict=True, xref_stream_maximum_entries=100_000)
            if reader.is_encrypted or len(reader.pages) > 30:
                raise ValueError("Encrypted or oversized PDF")
            lines = []
            length = 0
            for page in reader.pages:
                text = page.extract_text() or ""
                length += len(text) + 1
                if length > MAX_TEXT:
                    raise ValueError("Document text exceeds limit")
                lines.append(text)
            text = "\n".join(lines)
    else:
        raise ValueError("Unsupported format")
    if not text.strip() or len(text) > MAX_TEXT:
        raise ValueError("No usable text or document too long")
    return text


def document_lines(text):
    for raw in text.splitlines():
        line = "".join(
            char for char in raw
            if ord(char) >= 32 and not 0xD800 <= ord(char) <= 0xDFFF and ord(char) not in (0xFFFE, 0xFFFF)
        ).strip()
        if line.startswith("### "):
            yield "Heading2", line[4:]
        elif line.startswith("## "):
            yield "Heading1", line[3:]
        elif line.startswith("# "):
            yield "Title", line[2:]
        elif line.startswith(("- ", "* ")):
            yield "BodyText", "• " + line[2:]
        elif line:
            yield "BodyText", line


def export_pdf(text):
    import reportlab
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    out = BytesIO()
    styles = getSampleStyleSheet()
    fonts = Path(reportlab.__file__).parent / "fonts"
    if "ResumeVera" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("ResumeVera", str(fonts / "Vera.ttf")))
        pdfmetrics.registerFont(TTFont("ResumeVeraBold", str(fonts / "VeraBd.ttf")))
    styles["BodyText"].fontName = "ResumeVera"
    for style in ("Title", "Heading1", "Heading2"):
        styles[style].fontName = "ResumeVeraBold"
    styles["BodyText"].spaceAfter = 5
    styles["BodyText"].leading = 14
    story = [Paragraph(escape(line), styles[style]) for style, line in document_lines(text)]
    SimpleDocTemplate(out, pagesize=A4, leftMargin=48, rightMargin=48, topMargin=48, bottomMargin=48).build(
        story or [Paragraph("Resume", styles["Title"])]
    )
    return out.getvalue()
