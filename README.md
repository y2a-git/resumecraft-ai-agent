# ResumeCraft AI

ResumeCraft runs a local browser workspace for tailoring a resume and preparing for interviews. It compares resume text to job-description terms, highlights relevant excerpts, extracts visible skills, qualifications, and experience from recognizable resume sections, preserves the supplied resume text in the export draft, and lets you compare both versions. Keyword coverage is a deterministic text heuristic. Applicant tracking systems use their own formats and rules.

## Run locally

Use Python 3.11 or 3.12. The regression workflow covers Windows, macOS, and Linux.

```sh
python -m pip install -r requirements.txt
python agent.py
```

Then open <http://localhost:8766> if the browser does not open. On Windows, use `start_windows.bat`. On macOS and Linux, use `bash start_mac_linux.sh`. If your system calls Python `python3`, use that command. Pasting text, running keyword mode, and exporting DOCX or Markdown work without installing document dependencies. The dependencies are needed for imports and direct PDF downloads.

### AI providers

- **Offline keyword mode** runs with an empty key and a cloud model selected. It uses no network and provides matching terms, gaps, and interview-prep prompts.
- **Gemini**, **OpenAI**, and **Groq** use the selected model at its fixed provider endpoint. Supply your own key. Model availability, account access, provider terms, quotas, and pricing vary.
- **Ollama** uses the loopback endpoint at port 11434 with `llama3.2`. Install Ollama, run `ollama pull llama3.2` once, and start its server. Select Ollama and leave the key blank.

The audit runs first. Local Ollama runs then use one combined post-audit request for grounded rewrite JSON and the interview guide (two model calls total). Cloud providers keep a separate rewrite request and interview request; those post-audit tasks run side by side when two workers are enabled. Set `RESUMECRAFT_CLOUD_WORKERS` (default 2) or `RESUMECRAFT_LOCAL_WORKERS` (default 1) to 1 or 2 before starting the app. Set `RESUMECRAFT_COMBINED_POST=0` to force split post-audit on Ollama, or `=1` to force combined post-audit on cloud. Provider requests use bounded generation settings (`max_tokens` / temperature per stage), a 30-second cloud socket timeout, and a 90-second local socket timeout. A rate-limit response asks the user to retry later. The UI streams stage progress with elapsed time during long runs and normalizes progress labels so only one ellipsis appears before the timer. The application also displays processing time, optional token usage when the provider reports it, and the stage breakdown. Duration stages show seconds; integer counters such as `post_audit_calls` stay unitless. Overlapping cloud task times can add up to more than elapsed wall time.

Prompt text no longer repeats the system safety instructions in every user message. Post-audit prompts send a short audit digest instead of the full audit draft, and keep resume facts in numbered excerpts for evidence checks. Export-bar headings use the theme-aware `--on-panel` token so light and dark themes keep readable contrast.

Model rewrites cite original line numbers and appear in a separate review tab. Deterministic checks surface changed numbers and dates and new vocabulary that could introduce skills, employers, or credentials. Model audit and interview text also need review. Excerpt matching and lexical warnings provide no semantic verification of candidate claims. Downloaded resume drafts contain original text and selected original excerpts. If a combined local reply omits only one of suggestions or interview text, only that half is re-requested; fully unusable combined JSON still falls back to split calls. When interview text remains unavailable after model attempts, a keyword-grounded battlecard is substituted without inventing employers, tools, or metrics.

## Documents

- **Import** text-based PDF and genuine DOCX up to 5 MiB. PDF input allows up to 30 pages. DOCX package and individual PDF stream decoding are subject to 20 MiB limits. Review and edit extracted text before running.
- **Export** a formatted genuine DOCX, direct PDF, or UTF-8 Markdown from the resume tab. The browser print action can also save a PDF. The interview tab offers a Markdown kit with assessment, rewrite suggestions, and interview preparation.
- Import has no OCR. Encrypted PDFs and files with no extractable text are rejected. Complex layouts, tables, and multicolumn PDFs may have imperfect reading order. Document checks covered accented Latin text, punctuation, and special characters. Direct PDF export embeds the bundled Bitstream Vera fonts, which have limited script coverage. Review the rendered document before use.

## Data handling

The app listens on IPv4 loopback and checks Host and Origin. POST requests require the matching local browser Origin. It limits request and document sizes and returns generic errors. Each model run requires confirmation before sending resume text, job-description text, and target details to the selected provider. The Ollama option sends input to the local server. Remove sensitive details from pasted text before consenting to a cloud run. The application uses keys for the request and keeps them out of saved records.

History is opt-in for each run. It includes the original resume, contact details, and generated results in an unencrypted `resumecraft_memory.json` file in the working directory. Writes replace the file atomically, with owner-only permissions on POSIX. Opening previously saved history also restricts its POSIX permissions. History retains up to 30 runs within a 32 MiB file budget. Turning history off leaves previously saved records on disk. Use **Delete** or **Clear History** to remove saved records. Windows file access follows the folder's access controls. Use a private working folder on a shared computer.

## Verification and benchmark

```sh
python -m unittest discover -v
python -m compileall -q -l .
python benchmark.py
```

The benchmark uses a deterministic mock provider with an 80 ms delay per call, seven runs per configuration, and three model calls per run. It measures the application pipeline, excluding provider network and browser latency. No key or external service is used.

| Worker limit | Median pipeline | Median post-audit phase |
| --- | ---: | ---: |
| 1 | 241.3 ms | 160.9 ms |
| 2 | 161.4 ms | 81.0 ms |

The measured simulated speedup was 1.50× on Linux with Python 3.12. Live timings and provider compatibility depend on the model and its service. Local checks exercised offline startup, Chromium uploads and downloads, editable imported text, and independent DOCX and PDF parsing.

### Local Ollama measurement notes (synthetic fixtures)

Measured on the acceptance workstation with `llama3.2`, identical synthetic resume/JD fixtures, and the generation caps above. Values vary by machine load; treat them as observed samples rather than guarantees.

| Run | Calls | Wall time | Notes |
| --- | ---: | ---: | --- |
| Baseline acceptance (workers=2, 3 calls) | 3 | 42.19 s | Pre-change live acceptance |
| Baseline profile cold / warm sequential | 3 | 33.8 s / 29.8 s | Pre-change local profile |
| Baseline profile warm workers=2 | 3 | 23.9 s | Pre-change local profile |
| After change cold combined | 2 | ~23.2 s | Model unload then first run |
| After change warm combined | 2 | ~11.3 s | 4 grounded suggestions; original resume preserved |
| After change warm split workers=2 | 3 | ~22.9 s | `RESUMECRAFT_COMBINED_POST=0` |
| RC-PR-02 cold combined | 2 | 22.97 s | No fallback; 4 suggestions; original preserved |
| RC-PR-02 warm combined (5 runs) | 2 | min 10.28 / median 11.29 / max 13.75 s | 0/5 fallbacks; original preserved |

Warm combined runs reported about 296 audit prompt tokens and about 720 combined-post prompt tokens on this fixture. Markdown-fenced JSON from local models is accepted. Independent acceptance on `f0a86b7` observed a median warm wall near 14.3 s, with one natural fallback when the local 3B model omitted a usable combined half. RC-PR-02 selective fallback only re-requests the missing half. Export-bar headings meet WCAG AA contrast in light and dark themes (measured ≈13.5:1). Original resume text remains in the export draft; rewrite suggestions still require valid source line references.

### Known limitations

- Live Gemini, OpenAI, and Groq smoke tests still require operator-supplied credentials and are not claimed here.
- Small local models can paraphrase weakly or raise lexical warnings; they do not authorize resume fabrication.
- POSIX history permission hardening is covered in CI on Linux/macOS and skipped on Windows.

## Next development checkpoint

Run consented cloud provider smoke tests when credentials are available. Broaden candidate review of grounded rewrite quality on 3B local models and continue PDF glyph or layout coverage.

## License

A license file is pending maintainer confirmation.

## Release baseline — v0.1.0 (local/offline)

Founder approved and PR #1 merged on 2026-12-11. Independent acceptance verified local/offline functionality, privacy, exports and UI at `3f47e6c7`; 40 tests passed, one Windows POSIX-only skip, all 12 CI jobs passed. Warm median 12.744 s; cold fallback 45.604 s. Cloud-provider live compatibility is not verified. The [v0.1.0 local/offline release](https://github.com/y2a-git/resumecraft-ai-agent/releases/tag/v0.1.0) is published from commit `19d566265b06f93de6ab221d613462b02cf6c8c5`. All six post-merge regression jobs passed on that commit.
