"""Display formatting for the copilot window: rounded numbers, plain dates, plain variable names.

Everything here reads the structured tool result (assess_unit), never the LLM's text, and rounds
only for the screen. The tools, the number check (guard.py) and the prompt keep full precision,
so the evaluation is unaffected (decision of 2026-11-18, option C).

    signed_pp(1.918)                -> "+1.9 pp"
    percent(0.546)                  -> "55%"
    short_date("2020-07-06 00:00")  -> "6 Jul 2020"
    period(first, last)             -> "6 Jul to 20 Nov 2020"
    status(result)                  -> Status(tone, chip, line, reason) from the existing verdict
    tiles(result)                   -> the four metric tiles of an answer card

No thresholds are decided here: the verdict comes from policy.py through assess_unit, and the
reason sentence is the fixed wording in prompts.VERDICT_WORDING.
"""
import re
from dataclasses import dataclass
from datetime import datetime

from copilot import prompts

DISPLAY_NAMES = {
    "head_ft_lbf_lbm": "polytropic head",
    "speed_rpm": "speed",
    "flow_acfm": "flow",
    "eff_poly": "polytropic efficiency",
}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# tone: which palette colour the chip and the sidebar dot use (ui_theme.TONES)
CHIP = {
    "above_expected": ("good", "Better than expected"),
    "within_band": ("good", "No clear change"),
    "inconclusive": ("warn", "Inconclusive"),
    "below_expected": ("warn", "Below expected"),
    "too_few_records": ("none", "Too few records"),
}
SHORT_LINE = {
    "above_expected": "Running better than expected",
    "within_band": "Within the band",
    "inconclusive": "Methods disagree",
    "below_expected": "Running below expected",
    "too_few_records": "Too few test records",
}


def display_name(var: str) -> str:
    return DISPLAY_NAMES.get(var, var)


def signed_pp(x: float) -> str:
    """One decimal with its sign. -0.04 shows as 0.0, not -0.0."""
    v = round(float(x), 1)
    return "0.0 pp" if v == 0 else f"{v:+.1f} pp"


def pp_range(low: float, high: float) -> str:
    return f"{signed_pp(low)[:-3]} to {signed_pp(high)}"


def percent(fraction: float) -> str:
    return f"{round(float(fraction) * 100):d}%"


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.strip()[:19])


def short_date(stamp: str) -> str:
    d = _parse(stamp)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def period(first: str, last: str) -> str:
    """'6 Jul to 20 Nov 2020'; the year is written once when both ends share it."""
    a, b = _parse(first), _parse(last)
    if a.date() == b.date():
        return short_date(first)
    head = f"{a.day} {MONTHS[a.month - 1]}" + ("" if a.year == b.year else f" {a.year}")
    return f"{head} to {short_date(last)}"


STAMP = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2})(?::\d{2})?)?\b")


def plain_dates(text: str) -> str:
    """'2019-07-07 12:00:00' -> '7 Jul 2019, 12:00' inside a tool message (midnight drops the time)."""
    def one(m):
        day, time = m.group(1), m.group(2)
        return short_date(day) + (f", {time}" if time and time != "00:00" else "")
    return STAMP.sub(one, text)


def sentence(text: str) -> str:
    """Capital first letter, the rest unchanged ('unit D has ...' -> 'Unit D has ...')."""
    return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class Status:
    tone: str          # good, warn, none (grey) or fail (red)
    chip: str          # text of the coloured pill
    line: str          # one short line for the sidebar
    reason: str        # one sentence for the answer card
    note: str = ""     # the unconfirmed flag, shown under the reason


def status(result: dict) -> Status:
    """From one assess_unit result (single window). Refusals are grey, other tool errors red."""
    if not result.get("ok"):
        err = result.get("error", {})
        if err.get("code") == "no_test_records":
            return Status("none", "No baseline", "No test records", sentence(plain_dates(err.get("message", ""))))
        return Status("fail", "Failed", "Not available", err.get("message", ""))
    d = result["data"]
    verdict = d["verdict"]
    tone, chip = CHIP[verdict]
    th = d["thresholds"]                            # the same fill as prompts._verdict_lines()
    wording = prompts.VERDICT_WORDING[verdict].format(band=th["band_pp"], min_records=th["min_records"])
    reason = wording[0].upper() + wording[1:] + "."
    line = SHORT_LINE[verdict]
    note = ""
    if d["unconfirmed"]:
        line += " · unconfirmed"
        note = "Unconfirmed: most records are outside the training range, where every method's error is larger."
    return Status(tone, chip, line, reason, note)


def outside_note(result: dict) -> str:
    """'polytropic head: 87, speed: 17': model inputs outside the training range, most first."""
    d = result["data"]
    counts = [(display_name(v), d["context"]["variables"][v]["n_outside_training_range"])
              for v in d["training_range"] if v in d.get("context", {}).get("variables", {})]
    counts = [(n, c) for n, c in counts if c]
    return ", ".join(f"{n}: {c}" for n, c in sorted(counts, key=lambda nc: -nc[1]))


def tiles(result: dict) -> list[tuple[str, str, str]]:
    """(label, value, note) for the four tiles; [] when the result has no verdict to show."""
    if not result.get("ok") or "verdict" not in result.get("data", {}):
        return []
    ev = result["data"]["evidence"]
    if "lowest_pp" not in ev:                       # too_few_records carries only the count
        return [("Test records", f"{ev['n']:,}", "")]
    return [
        ("Method range", pp_range(ev["lowest_pp"], ev["highest_pp"]), "expected minus measured"),
        ("Median deviation", signed_pp(ev["median_deviation_pp"]), "across the methods"),
        ("Test records", f"{ev['n']:,}", "12 h averages"),
        ("Outside training range", percent(ev["outside_training_range_share"]), outside_note(result)),
    ]


def unit_period(result: dict) -> str:
    """'Unit B · 6 Jul to 20 Nov 2020'."""
    d = result["data"]
    return f"Unit {d['unit']} · {period(d['first'], d['last'])}"


def card_result(tool_results: list[dict]) -> dict | None:
    """The result an answer card is drawn from: the last single-window assess_unit of the turn,
    or a no_test_records refusal. None for answers with neither (lookups, rules)."""
    for r in reversed(tool_results):
        if r.get("ok") and "verdict" in r.get("data", {}) and r["data"].get("bucket") is None:
            return r
        if not r.get("ok") and r.get("error", {}).get("code") == "no_test_records":
            return r
    return None
