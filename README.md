<div align="center">

# ResumeCraft AI

**Free, local AI Resume Builder, ATS Evidence Auditor & Day-of Interview Battlecard Agent — exports directly to PDF, Microsoft Word (`.doc`), and Markdown with zero `pip install`.**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-brightgreen.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(Stdlib%20Only)-teal.svg)](#quick-start-under-60-seconds)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](#quick-start-under-60-seconds)

> **Windows (No Python Needed):** Download `ResumeCraftAI.exe` directly from the [Latest Release](https://github.com/y2a-git/resumecraft-ai-agent/releases/latest) and double-click to start.

</div>

---

## Why ResumeCraft AI?

Most AI resume builders lock exports behind $29/month paywalls or hallucinate fake skills that fail during real interviews. **ResumeCraft AI** runs 100% locally in your browser with a **evidence-grounding approach** (AI output still requires review):

| Feature | Paid AI Resume Builders | ResumeCraft AI |
| :--- | :--- | :--- |
| **Cost** | $19–$49/month | **Free to use; licensing confirmation pending** |
| **Setup Friction** | Accounts, Docker, or `pip` errors | **Double-click launch (zero dependencies)** |
| **Resume Exports** | Paywalled PDF/Word downloads | **1-Click ATS PDF, Word (`.doc`) & Markdown** |
| **Privacy** | Stores resumes on third-party servers | **Local history; optional Gemini requests send input to the provider** |
| **Offline Mode** | Unusable without payment | **Built-in Local ATS Scanner + 5-Sec Sample Demo** |
| **Interview Prep** | Separate paid add-on | **Included Gap-Targeted Interview Battlecard** |

---

## How the 4-Stage Agent Pipeline Works

```mermaid
graph LR
    A[Resume + Job Description] --> B[Local ATS Keyword Engine]
    B --> C[Step 1: Evidence-Grounded Audit]
    C --> D[Step 2: Honest Bullet Rewrites]
    D --> E[Step 3: Formatted ATS Resume Builder]
    E --> F[Step 4: Day-of Interview Battlecard]
    F --> G[Export PDF / Word .doc / Markdown]
```

1. **Formatted Resume Builder:** Generates an ATS-clean, single-column white-paper resume directly in your browser with 1-click **PDF**, **Microsoft Word (`.doc`)**, and **Markdown (`.md`)** export.
2. **Evidence-Grounded ATS Audit:** Calculates keyword match scores and cites exact phrases from your resume—highlighting both verified strengths and missing JD terms.
3. **Honest Bullet Rewrites:** Strengthens existing bullets using `[Add Metric]` placeholders instead of inventing fake numbers.
4. **Day-of Interview Battlecard:** Creates a 30-second pitch, 5 gap-probing interview questions with STAR hints, a red-flag defense, and sharp questions to ask the hiring manager.

---

## Quick Start (Under 60 Seconds)

1. Click the green **`Code`** button above → **Download ZIP** (or download from **Releases**).
2. Extract the ZIP folder on your computer.
3. Launch the app:
   * **Windows:** Double-click `start_windows.bat`
   * **macOS / Linux:** Run `bash start_mac_linux.sh` in Terminal
4. Your browser opens automatically at `http://localhost:8766`.
5. Click **"Load Sample Data (Try in 5s)"** → **"Build Tailored Resume & Battlecard"** to preview the formatted Resume Builder and export buttons immediately offline.
6. Paste a free Gemini API key from Google AI Studio to unlock full live AI restructuring and interview coaching.

---

## Roadmap
- [x] Zero-dependency local web UI & cross-platform launchers
- [x] Formatted ATS Resume Builder with **PDF**, **Word (`.doc`)**, and **Markdown** exports
- [x] Local ATS Keyword Scanner + 1-click Sample Data
- [x] 4-Stage Grounded Agent Pipeline + local application history (`resumecraft_memory.json`)
- [ ] Multiple ATS resume layout themes (Classic, Modern, Compact)
- [ ] Local `.pdf` and `.docx` drag-and-drop resume upload parser
- [ ] Ollama integration for 100% offline local LLMs

*Found this helpful for your job search? Give it a **Star** to help others discover it, or open an [Issue](https://github.com/y2a-git/resumecraft-ai-agent/issues) to request a feature!*

---

## License
The README previously declared MIT licensing; a license file is pending maintainer confirmation.

## Privacy and limitations
Offline keyword matching is a heuristic, not a validated ATS score. Live Gemini mode sends resume and job-description text to the configured provider; remove sensitive information first. Review generated claims and exports before submitting. Word export is `.doc`, not `.docx`.


## Development checkpoint

Development branch: local API host/origin validation, bounded JSON requests, explicit Gemini opt-in, atomic history writes and offline regression tests. History remains plaintext on disk; clear it when using a shared computer.

Run regression tests with `python -m unittest discover -v` after installing any required dependencies. Test and release verification are pending.


### Model integration checkpoint

Added fixed-endpoint OpenAI, Groq and local Ollama model options alongside Gemini. Blank key uses keyword-only mode except when Ollama is selected; install and run Ollama with llama3.2 first. Live provider compatibility is not yet verified.


### Workspace checkpoint

Added light/dark theme switching, system theme detection and keyboard focus indicators. Gemini remains the default model selection. Browser visual and accessibility verification is pending.


### Stabilization checkpoint

Genuine local DOCX export is implemented with basic formatting. Added ZIP/XML integrity and unknown-model rejection tests. Word rendering remains unverified.


### Document capabilities

For PDF/DOCX import and PDF export, install local dependencies with `python -m pip install -r requirements.txt` before starting the application. Select a text-based PDF or DOCX (up to 5 MB; PDF up to 30 pages), review extracted text, and use the PDF or Word download buttons. Scanned and encrypted PDFs are not supported.
Basic formatting only; complex layouts and full multilingual PDF rendering are not guaranteed. Browser and office application acceptance remains pending.
