"""RC-PR-02 public readiness regression coverage."""
import json
import re
import unittest
from unittest.mock import patch

import agent


RESUME = "Analyst | Original Co | 2021–2023\n- Automated Python reports for finance.\nBSc Statistics"
JD = "Python reports and Kubernetes"


def contrast_ratio(foreground, background):
    def channel(value):
        value /= 255.0
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    def luminance(color):
        red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
        return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue)

    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


class PublicReadinessTests(unittest.TestCase):
    def test_export_bar_uses_theme_token_not_hardcoded_light_gray(self):
        self.assertNotIn("color:#e5e7eb", agent.HTML_PAGE)
        self.assertIn(".export-bar-title", agent.HTML_PAGE)
        self.assertIn("color: var(--on-panel)", agent.HTML_PAGE)
        self.assertIn('--on-panel: #f3f4f6', agent.HTML_PAGE)
        self.assertIn('--on-panel: #172033', agent.HTML_PAGE)
        self.assertGreaterEqual(agent.HTML_PAGE.count("export-bar-title"), 3)  # CSS + two headings
        self.assertEqual(agent.HTML_PAGE.count("<div class=\"export-bar-title\">"), 2)

    def test_export_bar_heading_contrast_meets_wcag_aa(self):
        # Theme tokens used by .export-bar-title on .export-bar (panel background).
        self.assertGreaterEqual(contrast_ratio("#f3f4f6", "#1f2937"), 4.5)  # dark
        self.assertGreaterEqual(contrast_ratio("#172033", "#e5eaf2"), 4.5)  # light

    def test_timing_stages_keep_counts_unitless(self):
        lines = agent.format_timing_stages(
            {
                "model_audit": 1.5,
                "post_audit_calls": 1,
                "combined_post_audit": True,
                "combined_post_fallback": False,
                "total": 12.345,
            }
        )
        joined = "\n".join(lines)
        self.assertIn("post audit calls: 1", joined)
        self.assertNotIn("post audit calls: 1.00 s", joined)
        self.assertIn("model audit: 1.50 s", joined)
        self.assertIn("total: 12.35 s", joined)
        self.assertIn("countKeys", agent.HTML_PAGE)
        self.assertIn("post_audit_calls", agent.HTML_PAGE)
        self.assertIn("endsWith('_calls')", agent.HTML_PAGE)

    def test_progress_label_strips_duplicate_ellipsis(self):
        self.assertEqual(agent.normalize_progress_label("Running fit assessment…"), "Running fit assessment")
        self.assertEqual(agent.normalize_progress_label("Working..."), "Working")
        self.assertEqual(agent.normalize_progress_label("Ready"), "Ready")
        self.assertIn("normalizeProgressLabel", agent.HTML_PAGE)
        self.assertIn("formatRunProgress", agent.HTML_PAGE)
        # UI must not concatenate raw stage + ellipsis without normalization.
        self.assertNotIn("dataset.stage + '…", agent.HTML_PAGE)
        self.assertNotIn("${current}… ${elapsed}", agent.HTML_PAGE)

    def test_selective_fallback_requests_only_missing_interview(self):
        responses = [
            "Audit quote from Automated Python reports.",
            json.dumps(
                {
                    "highlights": [2],
                    "rewrites": [{"line": 2, "text": "Automated Python reports for finance."}],
                }
            ),
            "Interview guide grounded in Automated Python reports.",
        ]

        def complete(prompt, key, model, **_kwargs):
            return responses.pop(0)

        with patch.object(agent, "call_model", side_effect=complete) as model:
            entry = agent.run_resumecraft_agent(
                "Pat", "", "Acme", "Analyst", RESUME, JD, "", "ollama:llama3.2", model_consent=True
            )["entry"]
        self.assertEqual(model.call_count, 3)  # audit + combined + interview-only fallback
        self.assertTrue(entry["timings"]["combined_post_fallback"])
        self.assertEqual(entry["timings"]["post_audit_calls"], 2)
        self.assertEqual(len(entry["suggestions"]), 1)
        self.assertIn("Interview guide grounded", entry["battlecard"])
        self.assertIn(RESUME.splitlines()[0], entry["tailored_resume_md"])

    def test_invalid_combined_output_preserves_original_resume(self):
        responses = [
            "Audit only",
            "NOT VALID JSON AT ALL {{{{",
            '{"highlights":[2],"rewrites":[{"line":2,"text":"Automated Python reports for finance."}]}',
            "Recovered interview guide",
        ]

        def complete(prompt, key, model, **_kwargs):
            return responses.pop(0)

        with patch.object(agent, "call_model", side_effect=complete):
            entry = agent.run_resumecraft_agent(
                "Pat", "", "Acme", "Analyst", RESUME, JD, "", "ollama:llama3.2", model_consent=True
            )["entry"]
        self.assertTrue(entry["timings"]["combined_post_fallback"])
        self.assertIn("## ORIGINAL RESUME", entry["tailored_resume_md"])
        self.assertTrue(entry["tailored_resume_md"].endswith(RESUME))
        self.assertNotIn("Kafka", entry["tailored_resume_md"])
        self.assertEqual(len(entry["suggestions"]), 1)

    def test_keyboard_focus_styles_remain_present(self):
        self.assertIn("button:focus-visible", agent.HTML_PAGE)
        self.assertIn("outline: 3px solid var(--accent)", agent.HTML_PAGE)


if __name__ == "__main__":
    unittest.main()
