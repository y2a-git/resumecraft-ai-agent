"""Deterministic evidence selection and screening of model suggestions."""

import json
import re


def contains_term(text, term):
    return re.search(r"(?<![\w+#])" + re.escape(term) + r"(?![\w+#])", text, re.IGNORECASE) is not None


def source_excerpts(resume):
    return {
        number: line.strip()
        for number, line in enumerate(resume.splitlines(), 1)
        if line.strip()
    }


SECTION_LABELS = {
    "skills": "Skills",
    "core skills": "Skills",
    "technical skills": "Skills",
    "education": "Qualifications",
    "qualifications": "Qualifications",
    "certifications": "Qualifications",
    "education & certifications": "Qualifications",
    "experience": "Experience",
    "work experience": "Experience",
    "professional experience": "Experience",
    "employment history": "Experience",
}
CREDENTIAL = re.compile(r"\b(?:bsc|msc|mba|phd|bachelor|master|doctorate|diploma|certified|certification)\b", re.IGNORECASE)
EMPLOYMENT_DATES = re.compile(r"\b(?:19|20)\d{2}\b.*?\b(?:(?:19|20)\d{2}|present)\b", re.IGNORECASE)


def candidate_evidence(excerpts, matched):
    """Find relevant verbatim excerpts in recognizable resume sections."""
    category = None
    categories = {"Skills": [], "Qualifications": [], "Experience": []}
    for number, text in excerpts.items():
        heading = text.strip("#* :").casefold()
        if heading in SECTION_LABELS or text.startswith("#"):
            category = SECTION_LABELS.get(heading)
            continue
        dates = EMPLOYMENT_DATES.search(text)
        label = "Qualifications" if CREDENTIAL.search(text) else "Experience" if dates else category
        if label:
            matching = [term for term in matched if contains_term(text, term)]
            if matching or label == "Qualifications" or dates:
                categories[label].append({"line": number, "text": text[:300], "matches": matching})
    return {
        label: sorted(items, key=lambda item: len(item["matches"]), reverse=True)[:5]
        for label, items in categories.items()
        if items
    }


def select_highlights(excerpts, matched, preferred=()):
    relevant = {
        number: sum(contains_term(text, term) for term in matched)
        for number, text in excerpts.items()
        if 15 <= len(text) <= 300
    }
    ordered = dict.fromkeys([*preferred, *sorted(relevant, key=relevant.get, reverse=True)])
    return [
        excerpts[number] for number in ordered
        if type(number) is int and relevant.get(number, 0)
    ][:3]


def format_tailored_resume(resume, highlights):
    original = "## ORIGINAL RESUME\n" + resume
    if not highlights:
        return original
    return "## SELECTED HIGHLIGHTS\n" + "\n".join(line if line.startswith(("- ", "* ", "• ")) else "- " + line for line in highlights) + "\n\n" + original


def extract_json_object(response):
    """Parse a JSON object from raw model text, including fenced markdown replies."""
    if not isinstance(response, str):
        return None
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def read_suggestions(response, excerpts):
    """Accept only valid source references. Generated wording stays outside the resume."""
    data = extract_json_object(response)
    if not isinstance(data, dict):
        return [], [], ["The model did not return usable evidence references."]
    highlights = data.get("highlights")
    highlights = highlights[:6] if isinstance(highlights, list) else []
    warnings = []
    if any(type(number) is not int or number not in excerpts for number in highlights):
        warnings.append("Ignored highlight references outside the original resume.")
    highlights = [number for number in highlights if type(number) is int and number in excerpts]

    suggestions = []
    rewrites = data.get("rewrites")
    for item in rewrites[:4] if isinstance(rewrites, list) else []:
        if not isinstance(item, dict):
            continue
        number, proposed = item.get("line"), item.get("text")
        if type(number) is not int or number not in excerpts or not isinstance(proposed, str) or not proposed.strip():
            warnings.append("Ignored a proposed rewrite without a valid source excerpt.")
            continue
        source = excerpts[number]
        proposed = proposed.strip()[:500]
        # Compare with the quoted line, rather than allowing facts from another job.
        numbers = r"(?<!\w)\d+(?:[,.]\d+)*(?:%|\+)?"
        original_numbers = re.findall(numbers, source)
        proposed_numbers = re.findall(numbers, proposed)
        added_numbers = [token for token in dict.fromkeys(proposed_numbers) if token not in original_numbers]
        words = re.findall(r"[^\W_][\w+#.-]*", proposed, re.UNICODE)
        new_terms = list(dict.fromkeys(
            word for word in words if not word[0].isdigit() and not contains_term(source, word)
        ))
        flags = ["New or changed numbers/dates: " + ", ".join(added_numbers)] if added_numbers else []
        if original_numbers != proposed_numbers and not added_numbers:
            flags.append("Number/date sequence changed. Check the original values and their context.")
        if new_terms:
            flags.append("New wording may introduce skills, employers or credentials: " + ", ".join(new_terms))
        suggestions.append({"line": number, "source": source, "text": proposed, "warnings": flags})
    return highlights, suggestions, warnings
