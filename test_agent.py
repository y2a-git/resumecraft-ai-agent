import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent


class OfflineTests(unittest.TestCase):
    def test_keyword_boundaries(self):
        result = agent.local_ats_scan("Python and NoSQL", "Python SQL")
        self.assertIn("python", result["matched"])
        self.assertIn("sql", result["missing"])

    def test_no_fabricated_summary(self):
        result = agent.build_offline_resume_md("Engineer", "Example", "SQL", {"matched": ["sql"]})
        self.assertNotIn("proven execution", result)
        self.assertEqual(result, "## ORIGINAL RESUME\nSQL")

    def test_offline_no_network(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(agent, "MEMORY_FILE", str(Path(folder) / "history.json")),
            patch.object(agent.MODEL_OPENER, "open") as network,
        ):
            result = agent.run_resumecraft_agent(
                "Test", "", "Example", "Engineer", "Python", "Python SQL", "", "gemini-2.5-flash", save_history=True
            )
            network.assert_not_called()
            self.assertEqual(len(result["history"]), 1)

    def test_history_off_by_default(self):
        with patch.object(agent, "save_memory") as save, patch.object(agent, "load_memory", return_value=[]):
            result = agent.run_resumecraft_agent("Test", "", "Example", "Engineer", "Python", "Python SQL", "", "gemini-2.5-flash")
            save.assert_not_called()
            self.assertEqual(result["history"], [])

    def test_invalid_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            path.write_text("{}", encoding="utf-8")
            with patch.object(agent, "MEMORY_FILE", str(path)):
                self.assertEqual(agent.load_memory(), [])

    def test_docx_package(self):
        import io
        import xml.etree.ElementTree as ET
        import zipfile
        with zipfile.ZipFile(io.BytesIO(agent.make_docx("A & B < C\nRésumé"))) as archive:
            self.assertIsNone(archive.testzip())
            for name in ("[Content_Types].xml", "_rels/.rels", "word/document.xml"):
                ET.fromstring(archive.read(name))
            document = ET.fromstring(archive.read("word/document.xml"))
            self.assertIn("A & B < C", "".join(document.itertext()))
            self.assertIn("Résumé", "".join(document.itertext()))

    def test_unknown_model_rejected(self):
        with patch.object(agent.MODEL_OPENER, "open") as network:
            with self.assertRaises(ValueError):
                agent.call_model("test", "dummy", "unknown:model")
            network.assert_not_called()

if __name__ == "__main__":
    unittest.main()
