"""Deterministic evidence selection and screening of model suggestions."""

import json
import re


def contains_term(text, term):
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.IGNORECASE) is not None


def source_excerpts(resume):
    return {
        number: line.strip()
        for number, line in enumerate(resume.splitlines(), 1)
        if line.strip()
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


def read_suggestions(response, excerpts):
    """Accept only valid source references. Generated wording stays outside the resume."""
    try:
        data = json.loads(response)
    except (ValueError, TypeError):
        data = None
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
        numbers = r"(?<!\w)\d[\d,.]*(?:%|\+)?"
        original_numbers = set(re.findall(numbers, source))
        added_numbers = [token for token in dict.fromkeys(re.findall(numbers, proposed)) if token not in original_numbers]
        words = re.findall(r"[^\W_][\w+#.-]*", proposed, re.UNICODE)
        new_terms = list(dict.fromkeys(
            word for word in words if not word[0].isdigit() and not contains_term(source, word)
        ))
        flags = ["New or changed numbers/dates: " + ", ".join(added_numbers)] if added_numbers else []
        if new_terms:
            flags.append("New wording may introduce skills, employers or credentials: " + ", ".join(new_terms))
        suggestions.append({"line": number, "source": source, "text": proposed, "warnings": flags})
    return highlights, suggestions, warnings
