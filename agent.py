import datetime
import io
import zipfile
from xml.sax.saxutils import escape
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
import urllib.error
import urllib.request
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = 8766
MEMORY_FILE = "resumecraft_memory.json"
ALLOWED_MODELS = {
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
}

STOPWORDS = {
    "about", "above", "across", "after", "again", "against", "align", "also",
    "among", "an", "and", "any", "are", "around", "as", "at", "be", "because",
    "been", "before", "being", "below", "between", "both", "build", "building",
    "but", "by", "can", "company", "create", "day", "deliver", "design", "do",
    "does", "drive", "each", "end", "ensure", "experience", "for", "from",
    "full", "good", "great", "have", "help", "high", "how", "ideal", "impact",
    "in", "including", "into", "is", "it", "its", "job", "join", "key", "large",
    "lead", "looking", "make", "may", "more", "most", "must", "need", "new",
    "not", "of", "on", "one", "only", "or", "other", "our", "out", "over",
    "own", "part", "people", "plus", "position", "preferred", "qualifications",
    "requirements", "responsibilities", "role", "same", "scale", "seeking",
    "should", "skills", "some", "strong", "such", "support", "team", "teams",
    "technical", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "through", "time", "to", "tools", "under", "up",
    "use", "using", "very", "want", "we", "well", "what", "when", "where",
    "which", "while", "who", "will", "with", "within", "work", "working",
    "would", "year", "years", "you", "your",
}


def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_memory(entry):
    history = load_memory()
    history.insert(0, entry)
    history = history[:30]
    temporary = MEMORY_FILE + ".tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    os.replace(temporary, MEMORY_FILE)


def extract_keywords(text, top_n=24):
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", text.lower())
    cleaned = [t.strip(".-") for t in tokens if len(t.strip(".-")) > 2]
    filtered = [t for t in cleaned if t not in STOPWORDS and not t.isdigit()]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(top_n)]


def local_ats_scan(resume_text, jd_text):
    jd_keywords = extract_keywords(jd_text, top_n=24)
    resume_lower = resume_text.lower()
    matched = []
    missing = []
    for kw in jd_keywords:
        pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
        if re.search(pattern, resume_lower):
            matched.append(kw)
        else:
            missing.append(kw)
    score = int(round((len(matched) / len(jd_keywords)) * 100)) if jd_keywords else 0
    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "total_checked": len(jd_keywords),
    }


def build_offline_resume_md(role_title, company, resume_text, scan):
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    bullets = []
    summary_lines = []
    for ln in lines:
        if ln.startswith(("-", "*", "•")):
            bullets.append("- " + ln.lstrip("-*• ").strip())
        elif len(summary_lines) < 2 and len(ln) > 25:
            summary_lines.append(ln)
        else:
            bullets.append("- " + ln)

    matched_list = [k.upper() if len(k) <= 4 else k.title() for k in scan["matched"][:14]]
    skills_line = ", ".join(matched_list) if matched_list else "Add your verified core skills here"
    summary_text = (
        " ".join(summary_lines)
        if summary_lines
        else "Add a professional summary based on your actual experience."
    )
    experience_block = "\n".join(bullets) if bullets else "- Paste your experience bullets to populate this section."

    return (
        "## PROFESSIONAL SUMMARY\n"
        f"{summary_text}\n\n"
        "## CORE SKILLS (ATS-ALIGNED)\n"
        f"- **Verified Role Matches:** {skills_line}\n\n"
        "## PROFESSIONAL EXPERIENCE & HIGHLIGHTS\n"
        f"### Target Alignment: {role_title} ({company})\n"
        f"{experience_block}\n\n"
        "## EDUCATION & CERTIFICATIONS\n"
        "- Add your degree, institution, or key certifications here (or add a Gemini API key for full AI restructuring)."
    )


def call_gemini(prompt, api_key, model):
    safe_model = model if model in ALLOWED_MODELS else "gemini-2.5-flash"
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{safe_model}:generateContent"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        parts = body["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()


def call_model(prompt, api_key, model):
    """Use fixed provider endpoints; never accept an arbitrary URL from the browser."""
    if model in ALLOWED_MODELS:
        return call_gemini(prompt, api_key, model)
    endpoints = {
        "openai:gpt-4o-mini": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
        "groq:openai/gpt-oss-120b": ("https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-120b"),
        "ollama:llama3.2": ("http://127.0.0.1:11434/v1/chat/completions", "llama3.2"),
    }
    if model not in endpoints:
        raise ValueError("Unsupported model")
    url, model_id = endpoints[model]
    headers = {"Content-Type": "application/json"}
    if not model.startswith("ollama:"):
        headers["Authorization"] = "Bearer " + api_key
    payload = {"model": model_id, "messages": [{"role": "user", "content": prompt}], "stream": False}
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read(2097152).decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def run_resumecraft_agent(
    full_name, contact_info, company, role_title, resume_text, jd_text, api_key, model, save_history=False
):
    scan = local_ats_scan(resume_text, jd_text)
    matched_str = ", ".join(scan["matched"][:12]) or "None detected"
    missing_str = ", ".join(scan["missing"][:10]) or "None detected"

    if not api_key.strip() and not model.startswith("ollama:"):
        audit_text = (
            f"LOCAL KEYWORD MATCH (heuristic): {scan['score']}% ({len(scan['matched'])}/{scan['total_checked']} top JD terms matched)\n\n"
            f"Verified Matches Found in Your Resume:\n- {matched_str}\n\n"
            f"Missing High-Priority JD Terms:\n- {missing_str}\n\n"
            f"Recommended Next Step:\n"
            f"Review the missing keywords above. Only include skills you genuinely have hands-on experience with, "
            f"and feature them in your Professional Summary and top role bullets."
        )
        rewrites_text = (
            "OFFLINE STARTER REWRITE GUIDE (Add a free Gemini API key for custom line-by-line AI rewrites):\n\n"
            "Formula: [Strong Action Verb] + [JD Keyword] + [Measurable Outcome]\n\n"
            f"- Spotlight your verified matches ({matched_str}) in your top 3 bullets.\n"
            f"- Check missing JD terms ({missing_str}) and add any you actually used in production.\n"
            "- Replace passive openers ('Worked on...', 'Responsible for...') with ownership verbs ('Architected...', 'Automated...', 'Reduced...')."
        )
        tailored_resume_md = build_offline_resume_md(role_title, company, resume_text, scan)
        battlecard_text = (
            f"DAY-OF INTERVIEW BATTLECARD — {role_title} at {company}\n\n"
            "1. Likely Deep-Dive Questions Based on Your Resume Gaps:\n"
            f"   - Walk me through a real challenge involving {scan['missing'][0] if scan['missing'] else 'your core stack'}.\n"
            f"   - How does your work with {scan['matched'][0] if scan['matched'] else 'recent projects'} scale at our level?\n"
            "   - Describe a high-stakes production issue or architectural trade-off you owned end-to-end.\n\n"
            "2. 30-Second Positioning Pitch:\n"
            f"   Lead with your proven impact across {matched_str}, connecting it directly to {company}'s goals for this {role_title} role.\n\n"
            "3. Smart Questions to Ask the Interviewer:\n"
            f"   - What separates a solid {role_title} from an exceptional one in the first 90 days?\n"
            "   - What is the #1 technical or business bottleneck the team wants solved this quarter?"
        )
        mode = "Offline Local Engine (No API Key)"
    else:
        # Step 1: Evidence-Grounded ATS Audit
        audit_prompt = (
            "You are an expert Technical Recruiter and ATS Auditor.\n"
            f"Target Company: {company} | Role: {role_title}\n"
            f"Baseline Local Keyword Scan: {scan['score']}% | Matched: {matched_str} | Missing: {missing_str}\n\n"
            "STRICT GROUNDING RULE: Every strength you cite MUST quote a short phrase from the resume. "
            "Never invent tools, metrics, or skills not present in the resume.\n\n"
            "Output three concise sections:\n"
            "1) Fit Verdict & Realistic Score (0-100 with 1-sentence reason)\n"
            "2) Verified Strengths (3 bullets quoting exact short phrases from the resume)\n"
            "3) Critical Skill Gaps & Risks (top 3-5 gaps a recruiter will spot first)\n\n"
            f"RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{jd_text}"
        )
        audit_text = call_model(audit_prompt, api_key, model)

        # Step 2: Honest Bullet Refiner
        rewrite_prompt = (
            "You are an executive resume coach.\n"
            f"Based on this ATS Audit:\n{audit_text}\n\n"
            "Rewrite 4 existing bullets from the candidate's resume to align sharply with the Job Description.\n"
            "STRICT HONESTY RULE: Never fabricate metrics, tools, or titles. If a number is missing, insert '[Add Metric]'.\n"
            "Format each item cleanly as:\n"
            "- Original: ...\n"
            "- Upgraded: ...\n"
            "- Why it works: ...\n\n"
            f"RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{jd_text}"
        )

        # Step 3: Full Formatted ATS-Clean Tailored Resume
        builder_prompt = (
            "You are an expert ATS Resume Writer.\n"
            f"Build a complete, clean, ATS-optimized tailored resume for {full_name} applying to {role_title} at {company}.\n"
            "STRICT HONESTY RULE: Use ONLY real experience, roles, education, and skills from the candidate's resume. "
            "Do NOT invent companies, dates, or skills. Use '[Add Metric]' where numbers are missing.\n"
            "Do NOT include the candidate's name or contact header at the top (our app renders the header automatically).\n\n"
            "Use EXACTLY this Markdown structure (no code fences, no intro text):\n"
            "## PROFESSIONAL SUMMARY\n"
            "(3 crisp lines tailored to the target role)\n\n"
            "## CORE SKILLS\n"
            "- **Category:** skill1, skill2, skill3\n\n"
            "## PROFESSIONAL EXPERIENCE\n"
            "### Role Title | Company | Dates\n"
            "- Achievement bullet starting with an action verb\n\n"
            "## EDUCATION & CERTIFICATIONS\n"
            "- Degree or certification from the resume (or omit if none provided)\n\n"
            f"CANDIDATE RESUME:\n{resume_text}\n\nTARGET JOB DESCRIPTION:\n{jd_text}"
        )

        # Step 4: Day-of Interview Battlecard + Self-Review
        battlecard_prompt = (
            f"You are a senior hiring manager preparing a candidate for a {role_title} interview at {company}.\n"
            f"Based on this ATS Audit:\n{audit_text}\n\n"
            "Draft a crisp 1-page Day-of Interview Battlecard, then self-review it to eliminate generic fluff.\n"
            "Output ONLY the final polished Battlecard with these 4 sections:\n"
            "1) 30-Second Opening Pitch tailored to this role\n"
            "2) 5 Likely Tough Questions (probing the resume's gaps) + 2-line STAR framing hints\n"
            "3) Red-Flag Defense (how to honestly address the #1 gap if challenged)\n"
            "4) 3 Sharp Questions to Ask the Interviewer\n\n"
            f"RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{jd_text}"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            rewrites_text, tailored_resume_md, battlecard_text = pool.map(lambda prompt: call_model(prompt, api_key, model), (rewrite_prompt, builder_prompt, battlecard_prompt))
        mode = f"Live AI Agent ({model})"

    entry = {
        "id": uuid4().hex,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "full_name": full_name,
        "contact_info": contact_info,
        "company": company,
        "role_title": role_title,
        "score": scan["score"],
        "matched": scan["matched"],
        "missing": scan["missing"],
        "mode": mode,
        "audit": audit_text,
        "rewrites": rewrites_text,
        "tailored_resume_md": tailored_resume_md,
        "battlecard": battlecard_text,
    }
    if save_history:
        save_memory(entry)
    return {"entry": entry, "history": load_memory()}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ResumeCraft AI — Resume Builder & Interview Agent</title>
  <style>
    :root {
      --bg: #0b1120; --card: #111827; --panel: #1f2937; --border: #374151;
      --accent: #38bdf8; --green: #34d399; --amber: #fbbf24; --red: #f87171;
      --text: #f3f4f6; --muted: #9ca3af;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1120px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 1.7rem; color: var(--accent); letter-spacing: -0.02em; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .badge { background: #0369a1; color: #e0f2fe; padding: 5px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
    :root[data-theme="light"] { --bg: #eef2f7; --card: #ffffff; --panel: #e5eaf2; --border: #cbd5e1; --text: #172033; --muted: #475569; --accent: #075985; --green: #047857; --amber: #92400e; --red: #b91c1c; }
    :root[data-theme="light"] input, :root[data-theme="light"] select, :root[data-theme="light"] textarea, :root[data-theme="light"] pre, :root[data-theme="light"] .hist-item { background: #f8fafc; color: var(--text); }
    :root[data-theme="light"] button:not(.secondary) { color: white; }
    :root[data-theme="light"] .tab-btn:not(.active) { color: var(--muted); }
    button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 18px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; }
    @media (max-width: 820px) { .grid-2, .grid-3 { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    input, select, textarea {
      width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: #0b1120; color: var(--text); font-size: 0.92rem; margin-bottom: 12px;
    }
    textarea { resize: vertical; line-height: 1.45; }
    .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    button {
      background: var(--accent); color: #0b1120; font-weight: 700; border: none;
      padding: 10px 16px; border-radius: 8px; cursor: pointer; font-size: 0.9rem;
    }
    button:hover { opacity: 0.92; }
    button:disabled { opacity: 0.55; cursor: wait; }
    button.secondary { background: var(--panel); color: var(--text); border: 1px solid var(--border); }
    button.success { background: var(--green); color: #064e3b; }

    .score-banner {
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 14px;
      background: var(--panel); padding: 14px 18px; border-radius: 10px; margin-bottom: 16px;
    }
    .score-num { font-size: 2rem; font-weight: 800; color: var(--green); }

    /* Tabs */
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 16px; }
    .tab-btn { background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; font-size: 0.88rem; }
    .tab-btn.active { background: var(--accent); color: #0b1120; border-color: var(--accent); }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }

    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .chip { padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
    .chip.ok { background: rgba(52, 211, 153, 0.15); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.35); }
    .chip.miss { background: rgba(248, 113, 113, 0.15); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.35); }

    .section-title { color: var(--accent); font-weight: 700; font-size: 0.88rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 14px 0 8px; }
    pre {
      white-space: pre-wrap; background: #0b1120; padding: 15px; border-radius: 8px;
      border: 1px solid var(--border); line-height: 1.55; font-family: inherit; margin: 0; font-size: 0.92rem;
    }

    /* ATS-Clean White Paper Resume Sheet */
    .export-bar {
      display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between; align-items: center;
      background: var(--panel); padding: 12px 14px; border-radius: 8px; margin-bottom: 14px;
    }
    #resumeSheet {
      background: #ffffff; color: #111827; padding: 38px 44px; border-radius: 8px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.35); max-width: 840px; margin: 0 auto;
      font-family: 'Segoe UI', Calibri, Arial, sans-serif; line-height: 1.48;
    }
    .res-header { text-align: center; border-bottom: 2px solid #0f172a; padding-bottom: 12px; margin-bottom: 16px; }
    .res-name { font-size: 1.75rem; font-weight: 800; color: #0f172a; margin: 0; letter-spacing: 0.02em; }
    .res-headline { font-size: 1rem; font-weight: 600; color: #0369a1; margin-top: 3px; }
    .res-contact { font-size: 0.86rem; color: #374151; margin-top: 6px; }
    .res-sec-title {
      font-size: 0.92rem; font-weight: 800; color: #0f172a; text-transform: uppercase;
      letter-spacing: 0.07em; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; margin: 16px 0 8px;
    }
    .res-role { font-size: 0.98rem; font-weight: 700; color: #1e293b; margin: 10px 0 4px; }
    #resumeSheet p { margin: 4px 0 8px; font-size: 0.93rem; color: #1f2937; }
    #resumeSheet ul { margin: 4px 0 10px 20px; padding: 0; }
    #resumeSheet li { margin-bottom: 5px; font-size: 0.92rem; color: #1f2937; }

    .hist-item {
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
      padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: #0b1120; margin-bottom: 8px; cursor: pointer;
    }
    .hist-item:hover { border-color: var(--accent); }

    @media print {
      body { background: #fff !important; color: #000 !important; padding: 0 !important; }
      header, #inputCard, #historyCard, .score-banner, .tabs, .export-bar, .no-print { display: none !important; }
      #outputCard { border: none !important; background: #fff !important; padding: 0 !important; margin: 0 !important; }
      body.print-resume-only .tab-pane { display: none !important; }
      body.print-resume-only #tab-resume { display: block !important; }
      body.print-resume-only #resumeSheet { box-shadow: none !important; padding: 12px 18px !important; max-width: 100% !important; }
      body.print-battlecard-only .tab-pane { display: none !important; }
      body.print-battlecard-only #tab-battlecard { display: block !important; }
      body.print-battlecard-only pre { background: #fff !important; color: #000 !important; border: none !important; }
    }
  </style>
</head>
<body>
  <div style="max-width:1120px;margin:0 auto 12px;text-align:right"><button class="secondary" id="themeToggle" type="button" aria-pressed="false">Light theme</button></div>
  <div class="container">
    <header>
      <div>
        <h1>ResumeCraft AI</h1>
        <div class="sub">Local AI Resume Builder &bull; ATS Evidence Audit &bull; Day-of Interview Battlecard</div>
      </div>
      <span class="badge">v1.1 &bull; Zero-Install Local App</span>
    </header>

    <div id="inputCard" class="card">
      <div class="grid-2">
        <div>
          <label for="fullName">Your Full Name (For Formatted Resume Header)</label>
          <input id="fullName" placeholder="e.g., Alex Rivera" />
        </div>
        <div>
          <label for="contactInfo">Contact Line (Email | Phone | Location | LinkedIn)</label>
          <input id="contactInfo" placeholder="alex@email.com | +1 555-0199 | Austin, TX | linkedin.com/in/alexrivera" />
        </div>
      </div>

      <div class="grid-3">
        <div>
          <label for="company">Target Company</label>
          <input id="company" placeholder="e.g., Nimbus Cloud Analytics" />
        </div>
        <div>
          <label for="roleTitle">Target Role Title</label>
          <input id="roleTitle" placeholder="e.g., Senior Data Engineer" />
        </div>
        <div>
          <label for="model">AI model (optional live mode)</label>
          <select id="model">
            <option value="openai:gpt-4o-mini">OpenAI GPT-4o mini</option>
            <option value="groq:openai/gpt-oss-120b">Groq GPT-OSS 120B</option>
            <option value="ollama:llama3.2">Local Ollama llama3.2</option>
            <option value="gemini-2.5-flash" selected>gemini-2.5-flash (Fast & Recommended)</option>
            <option value="gemini-2.5-pro">gemini-2.5-pro (Deepest Reasoning)</option>
            <option value="gemini-2.0-flash">gemini-2.0-flash</option>
          </select>
        </div>
      </div>

      <div class="grid-2">
        <div>
          <label for="resume">Your Current Resume (Plain Text)</label>
          <label for="resumeFile">Import PDF or DOCX (optional)</label><input id="resumeFile" type="file" accept=".pdf,.docx" onchange="importResume(this)">
          <label><input type="checkbox" id="saveHistory" style="width:auto"> Save results and contact details on this device (unencrypted)</label>
          <textarea id="resume" rows="8" placeholder="Paste your resume text here..."></textarea>
        </div>
        <div>
          <label for="jd">Target Job Description</label>
          <textarea id="jd" rows="8" placeholder="Paste the job description here..."></textarea>
        </div>
      </div>

      <label for="apiKey">Selected provider API key (leave blank for keyword-only mode, except Ollama)</label>
      <input id="apiKey" type="password" placeholder="API key for selected provider" />

      <div class="actions">
        <button id="runBtn" onclick="runAgent()">Build Tailored Resume &amp; Battlecard</button>
        <button class="secondary" onclick="loadSample()">Load Sample Data (Try in 5s)</button>
      </div>
    </div>

    <div id="outputCard" class="card" style="display:none;">
      <div class="score-banner">
        <div>
          <div style="font-weight:700; font-size:1.12rem;" id="outTitle"></div>
          <div class="sub" id="outMeta"></div>
        </div>
        <div style="text-align:right;">
          <div class="score-num" id="outScore">0%</div>
          <div class="sub">Local Keyword Match (heuristic)</div>
        </div>
      </div>

      <div class="tabs">
        <button class="tab-btn active" data-tab="resume" onclick="switchTab('resume', this)">1. Formatted Resume Builder</button>
        <button class="tab-btn" data-tab="audit" onclick="switchTab('audit', this)">2. ATS Evidence Audit</button>
        <button class="tab-btn" data-tab="rewrites" onclick="switchTab('rewrites', this)">3. Honest Bullet Rewrites</button>
        <button class="tab-btn" data-tab="battlecard" onclick="switchTab('battlecard', this)">4. Interview Battlecard</button>
      </div>

      <!-- TAB 1: FORMATTED RESUME BUILDER -->
      <div id="tab-resume" class="tab-pane active">
        <div class="export-bar">
          <div class="sub" style="margin:0; color:#e5e7eb;"><strong>ATS-Clean Resume Ready</strong> &mdash; Export directly with intact formatting:</div>
          <div class="actions">
            <button class="success" onclick="printResumeOnly()">Save Resume PDF</button>
            <button onclick="downloadResumeWord(true)">Download PDF</button>
            <button onclick="downloadResumeWord()">Download Word (.docx)</button>
            <button class="secondary" onclick="downloadResumeMarkdown()">Download Markdown (.md)</button>
          </div>
        </div>
        <div id="resumeSheet"></div>
      </div>

      <!-- TAB 2: ATS AUDIT -->
      <div id="tab-audit" class="tab-pane">
        <div>
          <label>Matched JD Keywords</label>
          <div id="matchedChips" class="chips"></div>
        </div>
        <div style="margin-top:12px;">
          <label>Missing JD Keywords to Review</label>
          <div id="missingChips" class="chips"></div>
        </div>
        <div class="section-title">Evidence-Grounded ATS Audit</div>
        <pre id="auditOut"></pre>
      </div>

      <!-- TAB 3: BULLET REWRITES -->
      <div id="tab-rewrites" class="tab-pane">
        <div class="section-title">Honest Bullet Rewrites (Zero Hallucinations)</div>
        <pre id="rewritesOut"></pre>
      </div>

      <!-- TAB 4: INTERVIEW BATTLECARD -->
      <div id="tab-battlecard" class="tab-pane">
        <div class="export-bar">
          <div class="sub" style="margin:0; color:#e5e7eb;"><strong>Day-of Interview Cheat Sheet</strong></div>
          <div class="actions">
            <button class="secondary" onclick="printBattlecardOnly()">Print / Save Battlecard PDF</button>
            <button class="secondary" onclick="downloadFullKitMarkdown()">Export Full Kit (.md)</button>
          </div>
        </div>
        <pre id="battlecardOut"></pre>
      </div>
    </div>

    <div id="historyCard" class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <div class="section-title" style="margin:0;">Saved Application History (resumecraft_memory.json)</div>
        <button class="secondary" style="padding:6px 12px; font-size:0.8rem;" onclick="clearHistory()">Clear History</button>
      </div>
      <div id="historyList"></div>
    </div>
  </div>

  <script>
    let currentEntry = null;
    let historyCache = [];

    function escapeHtml(str) {
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function formatInlineBold(escapedText) {
      return escapedText.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    }

    function buildResumeInnerHtml(entry) {
      const md = entry.tailored_resume_md || '';
      const lines = md.split(/\r?\n/);
      let html = `
        <div class="res-header">
          <div class="res-name">${escapeHtml(entry.full_name || 'Your Name')}</div>
          <div class="res-headline">${escapeHtml(entry.role_title || '')}</div>
          <div class="res-contact">${escapeHtml(entry.contact_info || '')}</div>
        </div>
      `;

      let inList = false;
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          if (inList) { html += '</ul>'; inList = false; }
          continue;
        }
        if (line.startsWith('## ')) {
          if (inList) { html += '</ul>'; inList = false; }
          html += `<div class="res-sec-title">${escapeHtml(line.slice(3).trim())}</div>`;
        } else if (line.startsWith('### ')) {
          if (inList) { html += '</ul>'; inList = false; }
          html += `<div class="res-role">${formatInlineBold(escapeHtml(line.slice(4).trim()))}</div>`;
        } else if (line.startsWith('- ') || line.startsWith('* ')) {
          if (!inList) { html += '<ul>'; inList = true; }
          html += `<li>${formatInlineBold(escapeHtml(line.slice(2).trim()))}</li>`;
        } else {
          if (inList) { html += '</ul>'; inList = false; }
          html += `<p>${formatInlineBold(escapeHtml(line))}</p>`;
        }
      }
      if (inList) html += '</ul>';
      return html;
    }

    function switchTab(tabName, btnEl) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      if (btnEl) btnEl.classList.add('active');
      const pane = document.getElementById('tab-' + tabName);
      if (pane) pane.classList.add('active');
    }

    function loadSample() {
      document.getElementById('fullName').value = 'Alex Rivera';
      document.getElementById('contactInfo').value = 'alex.rivera@email.com | +1 555-0199 | Austin, TX | linkedin.com/in/alexrivera';
      document.getElementById('company').value = 'Nimbus Cloud Analytics';
      document.getElementById('roleTitle').value = 'Senior Data Engineer';
      document.getElementById('resume').value =
        'Senior Data Engineer with 8+ years building scalable batch and streaming data pipelines using Python, PySpark, SQL, AWS Glue, S3, and Snowflake.\n' +
        '- Engineered automated ETL workflows processing 120M daily records with schema validation and SCD Type 2 tracking.\n' +
        '- Cut Snowflake compute spend by 28% by clustering high-volume fact tables and tuning dbt incremental models.\n' +
        '- Mentored 4 engineers on CI/CD pipelines, automated testing, and production data quality monitoring.\n' +
        '- B.S. in Computer Science, State University.';
      document.getElementById('jd').value =
        'We are hiring a Senior Data Engineer to own our core cloud analytics platform.\n' +
        'Requirements:\n' +
        '- 6+ years with Python, SQL, PySpark, and cloud warehouses (Snowflake or BigQuery).\n' +
        '- Strong hands-on experience with dbt, Apache Airflow, Terraform, and AWS (S3, Glue, Redshift).\n' +
        '- Experience implementing data observability, Kafka streaming, and cost optimization at petabyte scale.\n' +
        '- Proven ability to partner with product managers and mentor junior engineers.';
    }

    function renderEntry(entry) {
      currentEntry = entry;
      document.getElementById('outputCard').style.display = 'block';
      document.getElementById('outTitle').textContent = `${entry.role_title} @ ${entry.company}`;
      document.getElementById('outMeta').textContent = `${entry.timestamp} • ${entry.mode}`;
      document.getElementById('outScore').textContent = `${entry.score}%`;

      const scoreEl = document.getElementById('outScore');
      scoreEl.style.color = entry.score >= 70 ? 'var(--green)' : (entry.score >= 45 ? 'var(--amber)' : 'var(--red)');

      document.getElementById('resumeSheet').innerHTML = buildResumeInnerHtml(entry);

      document.getElementById('matchedChips').innerHTML = (entry.matched || []).length
        ? entry.matched.map(k => `<span class="chip ok">${escapeHtml(k)}</span>`).join('')
        : '<span class="sub">No direct keyword matches detected.</span>';

      document.getElementById('missingChips').innerHTML = (entry.missing || []).length
        ? entry.missing.map(k => `<span class="chip miss">${escapeHtml(k)}</span>`).join('')
        : '<span class="sub">Great coverage — no major missing keywords!</span>';

      document.getElementById('auditOut').textContent = entry.audit;
      document.getElementById('rewritesOut').textContent = entry.rewrites;
      document.getElementById('battlecardOut').textContent = entry.battlecard;
    }

    function renderHistory(items) {
      historyCache = items || [];
      const el = document.getElementById('historyList');
      if (!historyCache.length) {
        el.innerHTML = '<div class="sub">No saved runs yet. Click "Load Sample Data (Try in 5s)" to preview the formatted Resume Builder!</div>';
        return;
      }
      el.innerHTML = historyCache.map((item, idx) => `
        <div class="hist-item" onclick="selectHistory(${idx})">
          <div>
            <strong>${escapeHtml(item.role_title)}</strong> @ ${escapeHtml(item.company)}
            <div class="sub">${escapeHtml(item.timestamp)} &bull; ${escapeHtml(item.mode)}</div>
          </div>
          <span class="chip ok">${item.score}% Match</span>
        </div>
      `).join('');
    }

    function selectHistory(idx) {
      if (historyCache[idx]) {
        renderEntry(historyCache[idx]);
        document.getElementById('outputCard').scrollIntoView({ behavior: 'smooth' });
      }
    }

    async function loadHistoryUI() {
      const res = await fetch('/api/history');
      renderHistory(await res.json());
    }

    async function runAgent() {
      const fullName = document.getElementById('fullName').value.trim() || 'Candidate Name';
      const contactInfo = document.getElementById('contactInfo').value.trim() || 'email@example.com | City, Country';
      const company = document.getElementById('company').value.trim() || 'Target Company';
      const roleTitle = document.getElementById('roleTitle').value.trim() || 'Target Role';
      const resume = document.getElementById('resume').value.trim();
      const jd = document.getElementById('jd').value.trim();
      const apiKey = document.getElementById('apiKey').value.trim();
      const model = document.getElementById('model').value;

      if (!resume || !jd) {
        alert('Please paste both your Resume and a Job Description (or click "Load Sample Data").');
        return;
      }

      const btn = document.getElementById('runBtn');
      btn.disabled = true;
      btn.textContent = (apiKey || model.startsWith("ollama:"))
        ? 'ResumeCraft AI Running (Audit → Rewrite → Build Resume → Battlecard)...'
        : 'Building Tailored Resume Locally...';

      if ((apiKey || model.startsWith("ollama:")) && !confirm("Send resume and job description to the selected model provider? Ollama uses your local server. Continue?")) {
        btn.disabled = false;
        btn.textContent = "Build Tailored Resume & Battlecard";
        return;
      }
      try {
        const res = await fetch('/api/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fullName, contactInfo, company, roleTitle, resume, jd, apiKey, model, saveHistory: document.getElementById('saveHistory').checked ? 'yes' : 'no' })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        renderEntry(data.entry);
        renderHistory(data.history);
        const firstTab = document.querySelector('.tab-btn[data-tab="resume"]');
        switchTab('resume', firstTab);
        document.getElementById('outputCard').scrollIntoView({ behavior: 'smooth' });
      } catch (err) {
        alert('Error: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Build Tailored Resume & Battlecard';
      }
    }

    function safeSlug(entry) {
      return `${entry.full_name || 'resume'}-${entry.company || 'role'}`
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-|-$/g, '');
    }

    function printResumeOnly() {
      if (!currentEntry) return;
      document.body.classList.remove('print-battlecard-only');
      document.body.classList.add('print-resume-only');
      window.print();
      setTimeout(() => document.body.classList.remove('print-resume-only'), 500);
    }

    function printBattlecardOnly() {
      if (!currentEntry) return;
      document.body.classList.remove('print-resume-only');
      document.body.classList.add('print-battlecard-only');
      window.print();
      setTimeout(() => document.body.classList.remove('print-battlecard-only'), 500);
    }

    async function importResume(input) {
      const file = input.files[0];
      if (!file) return;
      try {
        const ext = file.name.split(".").pop().toLowerCase();
        if (!["pdf","docx"].includes(ext) || file.size > 5242880) throw Error();
        const response = await fetch("/api/import/" + ext, {method:"POST", headers:{"Content-Type":"application/octet-stream"}, body:file});
        const data = await response.json();
        if (!response.ok) throw Error(data.error);
        document.getElementById("resume").value = data.text;
      } catch (e) { alert(e.message || "Unable to import document"); } finally { input.value = ""; }
    }
    async function downloadResumeWord(pdf = false) {
      if (!currentEntry) return;
      try {
        const text = [currentEntry.full_name, currentEntry.role_title, currentEntry.contact_info, currentEntry.tailored_resume_md].join('\n');
        const response = await fetch(pdf ? '/api/pdf' : '/api/docx', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text})});
        if (!response.ok) throw new Error('Export failed');
        const url = URL.createObjectURL(await response.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = 'ResumeCraft-' + safeSlug(currentEntry) + (pdf ? '.pdf' : '.docx');
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (error) { alert('Unable to export Word document.'); }
    }

    function downloadResumeMarkdown() {
      if (!currentEntry) return;
      const md = [
        `# ${currentEntry.full_name}`,
        `**${currentEntry.role_title}**`,
        `${currentEntry.contact_info}\n`,
        currentEntry.tailored_resume_md
      ].join('\n');
      const blob = new Blob([md], { type: 'text/markdown' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `ResumeCraft-${safeSlug(currentEntry)}.md`;
      a.click();
    }

    function downloadFullKitMarkdown() {
      if (!currentEntry) return;
      const md = [
        `# ResumeCraft AI Kit: ${currentEntry.role_title} @ ${currentEntry.company}`,
        `- **Candidate:** ${currentEntry.full_name}`,
        `- **Date:** ${currentEntry.timestamp}`,
        `- **Local ATS Keyword Match:** ${currentEntry.score}%`,
        `- **Matched Terms:** ${(currentEntry.matched || []).join(', ')}`,
        `- **Missing Terms:** ${(currentEntry.missing || []).join(', ')}`,
        `\n---\n\n# Tailored Resume\n\n${currentEntry.tailored_resume_md}`,
        `\n---\n\n# ATS Evidence Audit\n\n${currentEntry.audit}`,
        `\n---\n\n# Honest Bullet Rewrites\n\n${currentEntry.rewrites}`,
        `\n---\n\n# Day-of Interview Battlecard\n\n${currentEntry.battlecard}`
      ].join('\n');
      const blob = new Blob([md], { type: 'text/markdown' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `ResumeCraft-FullKit-${safeSlug(currentEntry)}.md`;
      a.click();
    }

    async function clearHistory() {
      await fetch('/api/clear', { method: 'POST' });
      loadHistoryUI();
    }

    const themeToggle = document.getElementById('themeToggle');
    function setTheme(light) {
      document.documentElement.dataset.theme = light ? 'light' : 'dark';
      themeToggle.textContent = light ? 'Dark theme' : 'Light theme';
      themeToggle.setAttribute('aria-pressed', String(light));
    }
    setTheme(window.matchMedia('(prefers-color-scheme: light)').matches);
    themeToggle.addEventListener('click', () => setTheme(document.documentElement.dataset.theme !== 'light'));
    loadHistoryUI();
  </script>
</body>
</html>
"""


def make_docx(text):
    """Build a minimal genuine Office Open XML document without dependencies."""
    paragraphs = []
    for line in text.splitlines():
        clean = "".join(c for c in line if ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF and ord(c) not in (0xFFFE, 0xFFFF))
        paragraphs.append('<w:p><w:r><w:t xml:space="preserve">' + escape(clean) + '</w:t></w:r></w:p>')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        archive.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        archive.writestr("word/document.xml", '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + "".join(paragraphs) + '<w:sectPr/></w:body></w:document>')
    return buffer.getvalue()


class ResumeCraftHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _trusted_request(self):
        hosts = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in hosts and (origin is None or origin == f"http://{host}")

    def do_GET(self):
        if not self._trusted_request():
            self._send_json({"error": "Forbidden"}, 403)
            return
        if self.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/history":
            self._send_json(load_memory())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._trusted_request():
            self._send_json({"error": "Forbidden"}, 403)
            return
        if self.path in ("/api/import/pdf", "/api/import/docx"):
            try:
                from documents import import_resume
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 5 * 1024 * 1024:
                    raise ValueError()
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError()
                self._send_json({"text": import_resume(self.rfile.read(length), self.path.rsplit("/", 1)[-1])})
            except ImportError:
                self._send_json({"error": "Install document dependencies using pip install -r requirements.txt"}, 503)
            except Exception:
                self._send_json({"error": "Unable to extract text from this document"}, 400)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 262144:
                self._send_json({"error": "Request too large or invalid"}, 413)
                return
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        except (ValueError, UnicodeError):
            self._send_json({"error": "Invalid request"}, 400)
            return
        if self.path in ("/api/docx", "/api/pdf"):
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError()
                data = json.loads(raw)
                if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                    raise ValueError()
                pdf = self.path == "/api/pdf"
                if pdf:
                    from documents import export_pdf
                    body = export_pdf(data["text"])
                else:
                    body = make_docx(data["text"])
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf" if pdf else "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                self.send_header("Content-Disposition", "attachment; filename=resume.pdf" if pdf else "attachment; filename=resume.docx")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ImportError:
                self._send_json({"error": "Install document dependencies first"}, 503)
            except Exception:
                self._send_json({"error": "Invalid document input"}, 400)
            return
        if self.path == "/api/run":
            try:
                if self.headers.get_content_type() != "application/json":
                    self._send_json({"error": "JSON required"}, 415)
                    return
                data = json.loads(raw)
                if not isinstance(data, dict) or any(not isinstance(v, str) for v in data.values()) or not data.get("resume", "").strip() or not data.get("jd", "").strip():
                    self._send_json({"error": "Resume and job description are required as text"}, 400)
                    return
                api_key = data.get("apiKey", "")
                result = run_resumecraft_agent(
                    data.get("fullName", "Candidate Name"),
                    data.get("contactInfo", ""),
                    data.get("company", "Target Company"),
                    data.get("roleTitle", "Target Role"),
                    data.get("resume", ""),
                    data.get("jd", ""),
                    api_key,
                    data.get("model", "gemini-2.5-flash"),
                    save_history=data.get("saveHistory") == "yes",
                )
                self._send_json(result)
            except urllib.error.HTTPError as e:
                self._send_json(
                    {"error": f"Model API error ({e.code}). Check your API key or try another model."},
                    400,
                )
            except (ValueError, TypeError):
                self._send_json({"error": "Invalid request or provider response"}, 400)
            except Exception:
                self._send_json({"error": "Unable to complete the request. Check configuration and try again."}, 500)
        elif self.path == "/api/clear":
            if self.headers.get("Origin") is None:
                self._send_json({"error": "Origin required"}, 403)
                return
            if os.path.exists(MEMORY_FILE):
                os.remove(MEMORY_FILE)
            self._send_json({"status": "cleared"})
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    print(f"ResumeCraft AI is running at {url}")
    print("Keep this window open while using the app. Close it or press Ctrl+C to stop.")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        HTTPServer(("127.0.0.1", PORT), ResumeCraftHandler).serve_forever()
    except KeyboardInterrupt:
        print("\nResumeCraft AI stopped.")