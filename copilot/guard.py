"""The number check: every number in the LLM's answer must come from this turn's tool results.

The LLM writes free text, so it could slip in a number no tool gave it. check_answer() runs in
code after the LLM answers and before the user sees it. Phase 4 uses it like this (option a):
on a failure, send rewrite_request() back to the LLM once; if the rewrite still fails, show the
answer with warning_text().

A number in the answer is supported when it matches a number in the tool results (or the
user's question) after rounding to the answer's decimals. Also accepted:
  - a fraction (value <= 1) times 100 (efficiency 0.787 written as 78.7%, share 0.72 as 72%)
  - the value without its sign ("1.97 pp better" from a deviation of -1.969)
  - the length of a list in a result ("8 methods")
  - numbers written inside result strings (the D refusal says "3 test-period records")
Not checked as numbers: dates and times, rule IDs (F1 to F7), cause IDs (C1 to C5), 0 and 1, and
markdown numbering at the start of a line ("### 2. Mechanical", "3) Check the seals").

Dates written as YYYY-MM-DD are checked separately: each must appear in a tool result, a tool
call's arguments or the question. Dates in words ("November 2020", "1 July") are not checked;
the system prompt tells the LLM to take dates from tools only.

Limitation: a number with few digits is checked weakly. "4 pp" matches any value from 3.5 to 4.5,
and with many numbers in the results one of them may fall there by chance. Measured against a
monthly assess_unit result: about 36% of made-up whole numbers pass, 24% with 1 decimal, 4% with
2 decimals. So the system prompt (prompts.py) tells the LLM to quote numbers as the tools give
them, with at least 2 decimals.
"""
import re

MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|" \
         r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
# removed from the text before numbers are read
EXEMPT = [
    r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?",     # 2020-10-02, 2020-10-02 12:00:00
    r"\d{4}-\d{2}\b",                                       # 2020-10
    r"\b\d{1,2}:\d{2}(?::\d{2})?\b",                         # 12:00
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTHS}\b",           # 1 July, 2nd Oct
    rf"\b{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!\.\d|,\d{{3}})",  # July 1, Oct 2nd
    rf"\b{MONTHS}\.?\s+(?:19|20)\d{{2}}\b",                 # October 2020
    r"\b(?:19|20)\d{2}\b",                                  # 2020 on its own
    r"\b[FC]\d\b",                                          # F6, C2
]
NUMBER = re.compile(r"(?<![\w.])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
ALWAYS_OK = {0.0, 1.0}


LIST_MARKER = re.compile(r"^(\s*(?:#+\s*|[*-]\s+)?)\d{1,2}[.)](?=\s)", re.MULTILINE)


def _strip_exempt(text: str) -> str:
    text = LIST_MARKER.sub(" ", text)
    for pattern in EXEMPT:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for each number in the text, signs dropped."""
    out = []
    for m in NUMBER.finditer(_strip_exempt(text)):
        raw = m.group(0)
        plain = raw.lstrip("+-−").replace(",", "")
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        out.append((raw, float(plain), decimals))
    return out


def allowed_numbers(results: list, extra_text: str = "") -> set[float]:
    """Every number in the tool results, as absolute values, plus the user's own numbers."""
    found: set[float] = set()

    def walk(obj):
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            found.add(abs(float(obj)))
        elif isinstance(obj, str):
            found.update(v for _, v, _ in numbers_in(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            found.add(float(len(obj)))
            for v in obj:
                walk(v)

    walk(results)
    found.update(v for _, v, _ in numbers_in(extra_text))
    # percent form only for fractions: scaling every value would triple the pool of matches
    return found | {v * 100.0 for v in found if v <= 1.0}


def allowed_dates(results: list, extra_text: str = "") -> set[str]:
    """Every YYYY-MM-DD date written anywhere in the results (timestamps included) or the question."""
    found = set(ISO_DATE.findall(extra_text))

    def walk(obj):
        if isinstance(obj, str):
            found.update(ISO_DATE.findall(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)

    walk(results)
    return found


def _supported(value: float, decimals: int, allowed: set[float]) -> bool:
    if value in ALWAYS_OK:
        return True
    tolerance = 0.5 * 10.0 ** -decimals + 1e-9        # what rounding to `decimals` can change
    return any(abs(value - v) <= tolerance for v in allowed)


def check_answer(answer: str, results: list, question: str = "") -> dict:
    """{'ok': bool, 'unsupported': [numbers and dates as written], 'numbers_checked': int,
    'dates_checked': int}."""
    allowed = allowed_numbers(results, question)
    found = numbers_in(answer)
    unsupported = [raw for raw, value, decimals in found if not _supported(value, decimals, allowed)]
    dates = ISO_DATE.findall(answer)
    known = allowed_dates(results, question)
    unsupported += [d for d in dict.fromkeys(dates) if d not in known]
    return {"ok": not unsupported, "unsupported": unsupported, "numbers_checked": len(found),
            "dates_checked": len(dates)}


def rewrite_request(unsupported: list[str]) -> str:
    """Sent back to the LLM once when the check fails."""
    return (f"These numbers or dates in your answer are not in any tool result: {', '.join(unsupported)}. "
            "Rewrite the answer using only numbers and dates from the tool results. Call a tool if you "
            "need one you do not have. Do not compute new numbers yourself.")


def warning_text(unsupported: list[str]) -> str:
    """Shown with the answer when the rewrite still fails."""
    return f"Warning: unverified number(s) or date(s), not found in any tool result: {', '.join(unsupported)}"
