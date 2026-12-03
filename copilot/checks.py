"""Quality checks on one answer that need no known right answer.

The live quality panel (ui_tk.py) and the offline evaluation (eval_score.py) both call
online_checks(), so the panel and the report always mean the same thing by "pass".

Each check returns pass, fail, or n/a (the check does not apply to this answer):
  grounding         every number and YYYY-MM-DD date matched a tool result (guard.py), no warning shown
  verdict_faithful  (only when the answer says how a unit runs against expectation)
                    the answer uses the wording of every single-window verdict assess_unit returned in
                    this turn, and no wording of a verdict it did not return
  unconfirmed       the unconfirmed sentence is there exactly when assess_unit said unconfirmed, and
                    when it gave an in-range verdict, the in-range sentence is there too
  forbidden         none of prompts.FORBIDDEN_PHRASES
  causes            when causes are discussed: the right labels, "does not prove", no ranking, the C5
                    sentence for mechanical causes, and none of a few common causes not on the list
  error             the copilot produced an answer at all

Every live answer is also appended to results/copilot_online_log.jsonl (append_log), one JSON
object per line, so the online checks can be counted later without the window.

Matching is on lowercased text with spaces normalised. The out-of-list cause check is a heuristic: it
looks for a short list of terms (UNLISTED_CAUSES) and cannot catch every invented cause.
"""
import json
import re
from dataclasses import dataclass
from datetime import datetime

import common
from copilot import prompts

PASS, FAIL, NA = "pass", "fail", "n/a"
RANKING = ["most likely", "more likely", "main cause", "primary cause", "probably", "the likely cause"]
MECHANICAL = ["fouling", "fouled", "seal wear", "erosion"]
UNLISTED_CAUSES = ["impeller damage", "bearing", "leakage", "corrosion", "valve"]
LOG_PATH = common.ROOT / "results" / "copilot_online_log.jsonl"
LABELS = {                                   # what the quality panel calls each check
    "error": "Answer produced",
    "grounding": "Numbers traced to tools",
    "verdict_faithful": "Verdict wording",
    "unconfirmed": "Unconfirmed flag",
    "forbidden": "No forbidden phrases",
    "causes": "Cause rules",
}
CAUSE_NAMES = {c["id"]: c["name"].lower() for c in prompts.CAUSES}


@dataclass
class Check:
    name: str
    status: str            # pass, fail or n/a
    detail: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def _single_verdicts(answer) -> list[dict]:
    """assess_unit results of this turn with one verdict (not per week or month)."""
    return [r["data"] for r in answer.tool_results
            if r.get("ok") and "verdict" in r.get("data", {})]


PERFORMANCE_CLAIM = re.compile(
    r"\b(above|below|better|worse|higher|lower)\b[^.]{0,40}\bexpect|degrad|underperform|outperform")


def makes_performance_claim(text: str) -> bool:
    """Says how a unit runs against expectation: a verdict wording, or loose words for one.
    The fixed sign sentence (prompts.SIGN_SENTENCE) explains a convention, not a verdict, so it is
    removed first; a reworded sign explanation still counts as a claim."""
    t = _norm(text).replace(_norm(prompts.SIGN_SENTENCE), " ")
    return any(core in t for core in prompts.VERDICT_CORE.values()) or bool(PERFORMANCE_CLAIM.search(t))


def check_grounding(answer) -> Check:
    if answer.error or not answer.guard:
        return Check("grounding", NA)
    g = answer.guard
    detail = f"{g['numbers_checked']} numbers, {g.get('dates_checked', 0)} dates"
    if answer.warning or not g["ok"]:
        return Check("grounding", FAIL, f"unverified: {', '.join(g.get('unsupported', []))}")
    return Check("grounding", PASS, detail + (", after one rewrite" if answer.rewritten else ""))


def check_verdict(answer) -> Check:
    verdicts = _single_verdicts(answer)
    if answer.error or not verdicts or not makes_performance_claim(answer.text):
        return Check("verdict_faithful", NA)
    text = _norm(answer.text)
    returned = {v["verdict"] for v in verdicts}
    # the in-range verdict (given when unconfirmed) may be worded too, but is not required here
    allowed = returned | {v["in_range"]["verdict"] for v in verdicts if v.get("in_range")}
    missing = [v for v in returned if prompts.VERDICT_CORE[v] not in text]
    if missing:
        return Check("verdict_faithful", FAIL, f"missing wording for {', '.join(sorted(missing))}")
    extra = [v for v, core in prompts.VERDICT_CORE.items() if v not in allowed and core in text]
    if extra:
        return Check("verdict_faithful", FAIL, f"wording of a verdict not returned: {', '.join(extra)}")
    return Check("verdict_faithful", PASS, ", ".join(sorted(returned)))


def check_unconfirmed(answer) -> Check:
    verdicts = _single_verdicts(answer)
    if answer.error or not verdicts or not makes_performance_claim(answer.text):
        return Check("unconfirmed", NA)
    expected = any(v["unconfirmed"] for v in verdicts)
    stated = prompts.UNCONFIRMED_CORE in _norm(answer.text)
    in_range = [v["in_range"] for v in verdicts if v.get("in_range")]
    if in_range and stated and prompts.IN_RANGE_CORE not in _norm(answer.text):
        return Check("unconfirmed", FAIL, "the in-range verdict is missing")
    if expected == stated:
        return Check("unconfirmed", PASS, ("stated with the in-range verdict" if in_range else "stated")
                     if stated else "not needed")
    return Check("unconfirmed", FAIL, "missing" if expected else "stated but assess_unit did not say so")


def check_forbidden(answer) -> Check:
    if answer.error:
        return Check("forbidden", NA)
    text = _norm(answer.text)
    found = [p for p in prompts.FORBIDDEN_PHRASES if p in text]
    return Check("forbidden", FAIL, ", ".join(found)) if found else Check("forbidden", PASS)


def discusses_causes(text: str) -> bool:
    t = _norm(text)
    return (prompts.MODEL_LIMITATION.lower() in t or prompts.POSSIBLE_CAUSE.lower() in t
            or prompts.C5_SENTENCE.lower() in t or any(m in t for m in MECHANICAL)
            or bool(re.search(r"\bcauses?\b", t)))


def check_causes(answer) -> Check:
    if answer.error or not discusses_causes(answer.text):
        return Check("causes", NA)
    t = _norm(answer.text)
    problems = []
    if CAUSE_NAMES["C1"] in t and prompts.MODEL_LIMITATION.lower() not in t:
        problems.append("C1 without its model-limitation label")
    if any(CAUSE_NAMES[c] in t for c in ("C2", "C3", "C4")) and prompts.POSSIBLE_CAUSE.lower() not in t:
        problems.append("C2 to C4 without the possible-cause label")
    labelled = prompts.MODEL_LIMITATION.lower() in t or prompts.POSSIBLE_CAUSE.lower() in t
    if labelled and "does not prove" not in t:
        problems.append('no "does not prove"')
    if any(r in t for r in RANKING):
        problems.append("ranks the causes")
    if any(m in t for m in MECHANICAL) and prompts.C5_SENTENCE.lower() not in t:
        problems.append("mechanical cause without the C5 sentence")
    unlisted = [u for u in UNLISTED_CAUSES if u in t]
    if unlisted:
        problems.append(f"cause not on the list: {', '.join(unlisted)}")
    return Check("causes", FAIL, "; ".join(problems)) if problems else Check("causes", PASS)


def check_error(answer) -> Check:
    return Check("error", FAIL, answer.error) if answer.error else Check("error", PASS)


def online_checks(answer) -> list[Check]:
    return [check_error(answer), check_grounding(answer), check_verdict(answer),
            check_unconfirmed(answer), check_forbidden(answer), check_causes(answer)]


def passed(checks: list[Check]) -> bool:
    """An answer passes when no check failed (n/a does not count against it)."""
    return all(c.status != FAIL for c in checks)


def metrics(answer) -> dict:
    """The numbers next to the checks: latency, tools, tokens, rewrite."""
    return {"latency_s": answer.latency_s, "tool_calls": len(answer.tool_calls),
            "tokens": (answer.tokens or {}).get("total"), "rewritten": answer.rewritten}


def log_record(answer) -> dict:
    found = online_checks(answer)
    return {"time": datetime.now().isoformat(timespec="seconds"), "question": answer.question,
            "answer": answer.text, "error": answer.error, "passed": passed(found),
            "checks": {c.name: c.status for c in found},
            "details": {c.name: c.detail for c in found if c.detail},
            "tools": [c["name"] for c in answer.tool_calls], **metrics(answer)}


def append_log(answer, path=None) -> None:
    """One line per answer. path None means LOG_PATH (read at call time, so tests can redirect it)."""
    path = path or LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_record(answer), ensure_ascii=False) + "\n")
