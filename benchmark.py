"""Compare one and two workers with scripted provider responses and fixed latency."""
from statistics import median
from time import sleep
from unittest.mock import patch

import agent


def fake_model(prompt, key, model, **_kwargs):
    sleep(0.080)
    if "Select up to" in prompt or "Return only one JSON object" in prompt:
        return '{"highlights":[1],"rewrites":[],"interview":"Sample interview guide"}'
    return "Sample model response"


def main():
    timings = {}
    with patch.object(agent, "call_model", side_effect=fake_model) as provider, patch.object(
        agent, "load_memory", return_value=[]
    ):
        for workers in (1, 2):
            values = []
            for _ in range(7):
                result = agent.run_resumecraft_agent(
                    "Sample", "", "Example", "Analyst", "- Automated Python reports for finance.",
                    "Python and SQL", "simulated-credential", "gemini-2.5-flash",
                    workers=workers, model_consent=True,
                )
                values.append(result["entry"]["timings"])
            timings[workers] = median(item["total"] for item in values)
            fanout = median(item["after_audit_wall"] for item in values)
            print(f"{workers} worker(s): total {timings[workers] * 1000:.1f} ms, post-audit {fanout * 1000:.1f} ms")
        assert provider.call_count == 42
    print(f"Speedup: {timings[1] / timings[2]:.2f}x (14 runs, 3 mock calls per run, 80 ms per call)")


if __name__ == "__main__":
    main()
