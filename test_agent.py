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
        self.assertIn("actual experience", result)

    def test_offline_no_network(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(agent, "MEMORY_FILE", str(Path(folder) / "history.json")), patch.object(agent, "call_gemini") as call:
                result = agent.run_resumecraft_agent("Test", "", "Example", "Engineer", "Python", "Python SQL", "", "gemini-2.5-flash")
                call.assert_not_called()
                self.assertEqual(len(result["history"]), 1)

    def test_invalid_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            path.write_text("{}", encoding="utf-8")
            with patch.object(agent, "MEMORY_FILE", str(path)):
                self.assertEqual(agent.load_memory(), [])

if __name__ == "__main__":
    unittest.main()
