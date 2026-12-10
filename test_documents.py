import unittest
from agent import make_docx
from documents import import_resume, export_pdf

class DocumentTests(unittest.TestCase):
    def test_docx_import(self):
        self.assertIn("Python & SQL", import_resume(make_docx("Python & SQL"), "docx"))

    def test_pdf_roundtrip(self):
        self.assertIn("Python", import_resume(export_pdf("Python & SQL"), "pdf"))

    def test_invalid_documents(self):
        for kind in ("pdf", "docx", "other"):
            with self.assertRaises(Exception):
                import_resume(b"invalid", kind)

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            import_resume(b"x" * (5 * 1024 * 1024 + 1), "pdf")
