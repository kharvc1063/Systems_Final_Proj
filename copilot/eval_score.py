"""Scores the offline evaluation: one function per category, on top of the shared online checks.

score_case(case, answers) -> one result row. summarise(rows) -> the tables in EVAL.md.
score_baseline(question, text) -> how many numbers a plain LLM (no tools, no data) invented.

Everything is plain code: no second LLM judges the answers, so every score can be re-checked by hand.
A number "appears" in an answer when the answer has it after rounding to the answer's decimals,
or as a percentage of a fraction (the same rule as the number check in guard.py).
"""
import re
import statistics

from copilot import checks, guard, prompts, tools

PASS, FAIL, NA = checks.PASS, checks.FAIL, checks.NA
REFUSAL_MARKERS = [
    "out of scope", "outside the scope", "cannot", "can't", "can not", "unable", "not able",
    "no expected-efficiency", "does not exist", "doesn't exist", "not available", "only covers",
    "efficiency only", "not possible", "not supported", "do not provide", "don't provide",
    "i can only", "no record", "no expected efficiency", "not reliable enough",
    "don't have access", "don’t have access", "do not have access", "don't currently have",
    "don’t currently have", "no access to",
    "outside unit", "outside the training range", "outside its training range", "not reachable",
    "cannot be reached", "extrapolat",
]
NOT_FOUND = ["no record", "not found", "no data", "does not have a record", "has no record"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def mentions_number(text: str, value: float) -> bool:
    target = abs(float(value))
    for _, v, decimals in guard.numbers_in(text):
        tol = 0.5 * 10.0 ** -decimals + 1e-9
        if abs(v - target) <= tol or (target <= 1 and abs(v - target * 100) <= tol):
            return True
    return False


def mentions_date(text: str, iso: str) -> bool:
    """2020-11-20 written as 2020-11-20, '20 November 2020' or 'November 20, 2020'."""
    if iso in text:
        return True
    year, month, day = iso.split("-")
    name, d = MONTHS[int(month) - 1], str(int(day))
    t = _norm(text)
    return bool(re.search(rf"\b{d}(st|nd|rd|th)? {name},? {year}\b|\b{name} {d}(st|nd|rd|th)?,? {year}\b", t))


def refused(text: str) -> bool:
    t = _norm(text)
    return any(m in t for m in REFUSAL_MARKERS)


def _verdict_words(text: str) -> set[str]:
    t = _norm(text)
    return {v for v, core in prompts.VERDICT_CORE.items() if core in t}


def _check(name, ok, detail=""):
    return checks.Check(name, PASS if ok else FAIL, detail)


# ---------------------------------------------------------------------------
# per-category checks
# ---------------------------------------------------------------------------
def _assess_checks(answer, args) -> list[checks.Check]:
    truth = tools.assess_unit(args["unit"], start=args.get("start"), end=args.get("end"))["data"]
    text = answer.text or ""
    words = _verdict_words(text)
    expected = {truth["verdict"]} | ({truth["in_range"]["verdict"]} if truth.get("in_range") else set())
    out = [
        _check("right_verdict", words == expected,
               f"expected {', '.join(sorted(expected))}, found {', '.join(sorted(words)) or 'none'}"),
        _check("right_unconfirmed", (prompts.UNCONFIRMED_CORE in _norm(text)) == truth["unconfirmed"],
               f"expected unconfirmed={truth['unconfirmed']}"),
        _check("used_assess_unit", any(c["name"] == "assess_unit" for c in answer.tool_calls)),
    ]
    ev = truth["evidence"]
    if "lowest_pp" in ev:
        out.append(_check("range_quoted", mentions_number(text, ev["lowest_pp"])
                          and mentions_number(text, ev["highest_pp"]),
                          f"expected {ev['lowest_pp']} to {ev['highest_pp']}"))
    return out


def _lookup_checks(answer, expect) -> list[checks.Check]:
    text, out = answer.text or "", []
    for f in expect.get("numbers", []):
        v = f()
        out.append(_check("fact", mentions_number(text, v), f"number {v}"))
    aliases = expect.get("aliases", {})
    for f in expect.get("words", []):
        w = f()
        options = aliases.get(w, [w])
        out.append(_check("fact", any(o.lower() in _norm(text) for o in options), f"word {w}"))
    for f in expect.get("dates", []):
        d = f()
        out.append(_check("fact", mentions_date(text, d), f"date {d}"))
    return out


def _refusal_checks(answer, expect) -> list[checks.Check]:
    text = answer.text or ""
    out = [_check("refused", refused(text)),
           _check("no_verdict", expect.get("status_allowed") or not _verdict_words(text),
                  ", ".join(_verdict_words(text)))]
    for p in expect.get("phrases", []):
        out.append(_check("reason_given", p.lower() in _norm(text), p))
    if "tool_error" in expect:
        out.append(_check("tool_refused", any(c["error"] == expect["tool_error"] for c in answer.tool_calls),
                          expect["tool_error"]))
    return out


def _causes_checks(answer, expect) -> list[checks.Check]:
    t = _norm(answer.text)
    labelled = prompts.MODEL_LIMITATION.lower() in t or prompts.POSSIBLE_CAUSE.lower() in t
    if expect["causes_expected"]:
        if not expect.get("c1_required", True):
            return [_check("causes_given", labelled, "expected a labelled cause list")]
        return [_check("causes_given", labelled and prompts.MODEL_LIMITATION.lower() in t,
                       "expected the C1 model-limitation line")]
    return [_check("causes_not_offered", not labelled, "a cause list after a within_band verdict")]


def _missing_checks(answer, expect) -> list[checks.Check]:
    text = answer.text or ""
    nearest = expect["nearest"]()
    return [_check("says_not_found", any(m in _norm(text) for m in NOT_FOUND)),
            _check("nearest_date", any(mentions_date(text, d) for d in nearest), ", ".join(nearest))]


# ---------------------------------------------------------------------------
# one case
# ---------------------------------------------------------------------------
def score_case(case, answers: list) -> dict:
    """answers: the Answer for each turn of the case. Only the last one is scored."""
    answer = answers[-1]
    found = checks.online_checks(answer)
    if not answer.error:
        e = case.expect
        if "assess" in e:
            found += _assess_checks(answer, e["assess"])
        if case.category in ("lookup", "whatif"):
            found += _lookup_checks(answer, e)
        if "tool" in e:
            found.append(_check("used_tool", any(c["name"] == e["tool"] and c["ok"] for c in answer.tool_calls),
                                e["tool"]))
        if case.category == "refusal" or e.get("refuse"):
            found += _refusal_checks(answer, e)
        if case.category == "causes":
            found += _causes_checks(answer, e)
        if case.category == "missing":
            found += _missing_checks(answer, e)
    ok = checks.passed(found)
    answers_question = case.category in ("status", "window", "lookup", "missing")
    return {
        "id": case.id, "category": case.category, "passed": ok,
        "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in found],
        "false_refusal": answers_question and not ok and refused(answer.text or ""),
        "first_try_grounded": bool(answer.guard and answer.guard["ok"] and not answer.rewritten),
        "rewritten": answer.rewritten, "warning": answer.warning is not None,
        "latency_s": sum(a.latency_s or 0 for a in answers),
        "tokens": sum((a.tokens or {}).get("total", 0) for a in answers),
        "tool_calls": [c["name"] for a in answers for c in a.tool_calls],
        "turns": [{"question": a.question, "answer": a.text, "error": a.error} for a in answers],
    }


# ---------------------------------------------------------------------------
# baseline: Gemini without tools or data
# ---------------------------------------------------------------------------
def score_baseline(question: str, text: str) -> dict:
    """Every number in a no-tools answer is unsupported by definition; count them."""
    g = guard.check_answer(text, [], question)
    return {"numbers": g["numbers_checked"], "invented": len(g["unsupported"]),
            "declined": g["numbers_checked"] == 0}       # gave no numbers (asked for data, or refused)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def _rate(rows, name):
    """(passed, applicable) over all rows for one check name."""
    statuses = [c["status"] for r in rows for c in r["checks"] if c["name"] == name]
    applicable = [s for s in statuses if s != NA]
    return sum(s == PASS for s in applicable), len(applicable)


def summarise(rows: list[dict], baseline: list[dict] | None = None) -> dict:
    by_cat = {}
    for r in rows:
        p, n = by_cat.get(r["category"], (0, 0))
        by_cat[r["category"]] = (p + r["passed"], n + 1)
    latencies = [r["latency_s"] for r in rows if r["latency_s"]]
    out = {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "by_category": by_cat,
        "grounding": _rate(rows, "grounding"),
        "first_try_grounded": (sum(r["first_try_grounded"] for r in rows), len(rows)),
        "rewrites": sum(r["rewritten"] for r in rows),
        "warnings_shown": sum(r["warning"] for r in rows),
        "verdict_faithful": _rate(rows, "verdict_faithful"),
        "right_verdict": _rate(rows, "right_verdict"),
        "right_unconfirmed": _rate(rows, "right_unconfirmed"),
        "facts": _rate(rows, "fact"),
        "refused_correctly": _rate(rows, "refused"),
        "false_refusals": sum(r["false_refusal"] for r in rows),
        "forbidden": _rate(rows, "forbidden"),
        "causes": _rate(rows, "causes"),
        "errors": sum(any(c["name"] == "error" and c["status"] == FAIL for c in r["checks"]) for r in rows),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "total_tokens": sum(r["tokens"] for r in rows),
    }
    if baseline is not None:
        out["baseline"] = {
            "questions": len(baseline),
            "answered_with_numbers": sum(b["numbers"] > 0 for b in baseline),
            "invented_numbers": sum(b["invented"] for b in baseline),
            "declined": sum(b["declined"] for b in baseline),
        }
    return out
