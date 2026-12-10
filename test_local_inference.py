"""Regression coverage for local inference prompt and call optimizations."""
import json
import os
import unittest
from unittest.mock import patch

import agent


RESUME = "Analyst | Original Co | 2021–2023\n- Automated Python reports for finance.\nBSc Statistics"
JD = "Python reports and Kubernetes"


class LocalInferenceTests(unittest.TestCase):
    def test_extract_json_object_handles_markdown_fences(self):
        from evidence import extract_json_object, read_suggestions

        fenced = '```json\n{"highlights":[2],"rewrites":[{"line":2,"text":"Automated Python reports for finance."}]}\n```'
        excerpts = agent.source_excerpts(RESUME)
        data = extract_json_object(fenced)
        self.assertEqual(data["highlights"], [2])
        preferred, suggestions, warnings = read_suggestions(fenced, excerpts)
        self.assertEqual(preferred, [2])
        self.assertEqual(len(suggestions), 1)

    def test_prompts_avoid_duplicating_system_instructions(self):
        audit = agent.build_audit_prompt("Acme", "Analyst", RESUME, JD)
        self.assertNotIn(agent.MODEL_INSTRUCTIONS, audit)
        self.assertIn(agent.ADVICE_RULE, audit)
        self.assertLessEqual(len(audit), len(RESUME) + len(JD) + 280)

    def test_post_prompts_use_audit_digest_not_full_draft(self):
        excerpts = agent.source_excerpts(RESUME)
        digest = "short digest"
        long_audit = "A" * 3000
        prompt = agent.build_tailoring_prompt(
            "Acme", "Analyst", ["python"], ["kubernetes"], excerpts, digest
        )
        self.assertIn(digest, prompt)
        self.assertNotIn(long_audit, prompt)
        self.assertIn('"audit_digest"', prompt)
        self.assertNotIn('"audit_draft"', prompt)

    def test_combined_local_path_uses_two_model_calls(self):
        responses = [
            "Audit quote: Automated Python reports.",
            json.dumps(
                {
                    "highlights": [2],
                    "rewrites": [{"line": 2, "text": "Automated Python reports for finance."}],
                    "interview": "Pitch using Automated Python reports only.",
                }
            ),
        ]

        def complete(prompt, key, model, *, max_tokens=None, temperature=None):
            agent.call_model.last_usage = {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
            return responses.pop(0)

        with patch.object(agent, "call_model", side_effect=complete) as model:
            result = agent.run_resumecraft_agent(
                "Pat",
                "",
                "Acme",
                "Analyst",
                RESUME,
                JD,
                "",
                "ollama:llama3.2",
                model_consent=True,
            )
        entry = result["entry"]
        self.assertEqual(model.call_count, 2)
        self.assertTrue(entry["timings"]["combined_post_audit"])
        self.assertEqual(entry["timings"]["post_audit_calls"], 1)
        self.assertEqual(len(entry["suggestions"]), 1)
        self.assertIn("Pitch using Automated Python reports", entry["battlecard"])
        self.assertIn("ORIGINAL RESUME", entry["tailored_resume_md"])
        self.assertIn(RESUME.splitlines()[0], entry["tailored_resume_md"])
        self.assertIn("audit", entry["token_usage"])
        self.assertIn("combined_post", entry["token_usage"])
        stages = [call.kwargs.get("max_tokens") for call in model.call_args_list]
        self.assertEqual(stages[0], agent.GENERATION_LIMITS["audit"]["max_tokens"])
        self.assertEqual(stages[1], agent.GENERATION_LIMITS["combined_post"]["max_tokens"])

    def test_cloud_path_keeps_parallel_post_audit_by_default(self):
        def complete(prompt, key, model, *, max_tokens=None, temperature=None):
            if "Return only one JSON object" in prompt:
                self.fail("cloud default should not use combined post-audit")
            if "Select up to three" in prompt:
                return '{"highlights":[2],"rewrites":[{"line":2,"text":"Automated Python reports for finance."}]}'
            if "interview preparation guide" in prompt:
                return "Interview guide"
            return "Audit text"

        with patch.object(agent, "call_model", side_effect=complete) as model:
            entry = agent.run_resumecraft_agent(
                "Pat",
                "",
                "Acme",
                "Analyst",
                RESUME,
                JD,
                "test-key",
                "gemini-2.5-flash",
                model_consent=True,
                workers=2,
            )["entry"]
        self.assertEqual(model.call_count, 3)
        self.assertFalse(entry["timings"]["combined_post_audit"])
        self.assertEqual(entry["timings"]["post_audit_calls"], 2)

    def test_progress_callback_emits_ordered_stages_for_local(self):
        events = []

        def complete(prompt, key, model, *, max_tokens=None, temperature=None):
            if "fit assessment" in prompt:
                return "Audit"
            return json.dumps(
                {
                    "highlights": [1],
                    "rewrites": [],
                    "interview": "Guide",
                }
            )

        with patch.object(agent, "call_model", side_effect=complete):
            agent.run_resumecraft_agent(
                "Pat",
                "",
                "Acme",
                "Analyst",
                RESUME,
                JD,
                "",
                "ollama:llama3.2",
                model_consent=True,
                status_callback=lambda stage, message: events.append(stage),
            )
        self.assertEqual(events[:2], ["audit", "post_audit"])

    def test_combined_flag_env_overrides(self):
        with patch.dict(os.environ, {"RESUMECRAFT_COMBINED_POST": "0"}):
            self.assertFalse(agent.use_combined_post_audit("ollama:llama3.2"))
        with patch.dict(os.environ, {"RESUMECRAFT_COMBINED_POST": "1"}):
            self.assertTrue(agent.use_combined_post_audit("gemini-2.5-flash"))

    def test_local_timeout_and_generation_helpers(self):
        self.assertEqual(agent.model_timeout("ollama:llama3.2"), agent.LOCAL_MODEL_TIMEOUT)
        self.assertEqual(agent.model_timeout("gemini-2.5-flash"), agent.MODEL_TIMEOUT)
        self.assertEqual(
            agent.generation_settings("interview"),
            (
                agent.GENERATION_LIMITS["interview"]["max_tokens"],
                agent.GENERATION_LIMITS["interview"]["temperature"],
            ),
        )


if __name__ == "__main__":
    unittest.main()
