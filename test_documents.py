import unittest

from agent import make_docx
from documents import export_pdf, import_resume


class DocumentTests(unittest.TestCase):
    def test_docx_import(self):
        self.assertIn("Python & SQL", import_resume(make_docx("Python & SQL"), "docx"))

    def test_pdf_roundtrip(self):
        self.assertIn("Python", import_resume(export_pdf("Python & SQL"), "pdf"))

    def test_invalid_documents(self):
        from zipfile import BadZipFile

        from pypdf.errors import PdfReadError

        for kind, error in (("pdf", PdfReadError), ("docx", BadZipFile), ("other", ValueError)):
            with self.subTest(kind=kind), self.assertRaises(error):
                import_resume(b"invalid", kind)

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            import_resume(b"x" * (5 * 1024 * 1024 + 1), "pdf")

    def test_encrypted_and_scanned_pdf(self):
        from io import BytesIO

        from pypdf import PdfWriter

        for encrypted in (False, True):
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            if encrypted:
                writer.encrypt("password")
            buffer = BytesIO()
            writer.write(buffer)
            with self.assertRaises(ValueError):
                import_resume(buffer.getvalue(), "pdf")

    def test_archive_uncompressed_budget(self):
        from io import BytesIO
        from unittest.mock import patch
        from zipfile import ZipFile

        package = BytesIO()
        with ZipFile(package, "w") as archive:
            archive.writestr("word/document.xml", "x" * 512)
        with patch("documents.MAX_DECOMPRESSED", 500), self.assertRaisesRegex(ValueError, "limits"):
            import_resume(package.getvalue(), "docx")

    def test_document_heading_and_text(self):
        from io import BytesIO

        from docx import Document
        from pypdf import PdfReader

        text = "# Résumé\n## Expérience\n- SQL & data < warehouse"
        doc = Document(BytesIO(make_docx(text)))
        self.assertEqual([p.text for p in doc.paragraphs], ["Résumé", "Expérience", "• SQL & data < warehouse"])
        self.assertTrue(doc.paragraphs[0].runs[0].bold)
        self.assertIn("SQL & data < warehouse", PdfReader(BytesIO(export_pdf(text))).pages[0].extract_text())
