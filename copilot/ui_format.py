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
    "inconclusive": ("neutral", "No consensus"),   # unconfirmed: "Outside training range" (status())
    "below_expected": ("warn", "Below expected"),
    "too_few_records": ("none", "Too few records"),
}
# every chip text status() can return: the sidebar width is measured from this list
ALL_CHIPS = tuple(chip for _, chip in CHIP.values()) + ("Outside training range", "No test data", "Failed")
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
    tone: str          # good, warn, neutral (slate blue), none (grey) or fail (red)
    chip: str          # text of the coloured pill
    line: str          # one short line for the sidebar
    reason: str        # one sentence for the answer card
    note: str = ""     # the unconfirmed flag, shown under the reason
    in_range: str = "" # the in-range verdict as one sentence (unconfirmed windows only)


IN_RANGE_SHORT = {
    "above_expected": "better than expected",
    "within_band": "no clear change",
    "inconclusive": "methods disagree",
    "below_expected": "below expected",
    "too_few_records": "too few records",
}


def in_range_sentence(ir: dict, thresholds: dict, methods: int) -> str:
    """'On the 79 of 174 records inside the training range, all 8 methods agree: running below its
    training-period expectation (possible degradation), median +1.9 pp.' From assess_unit's in_range."""
    wording = prompts.VERDICT_WORDING[ir["verdict"]].format(band=thresholds["band_pp"],
                                                            min_records=thresholds["min_records"])
    head = f"On the {ir['n']} of {ir['n_window']} records inside the training range"
    if ir["verdict"] == "too_few_records" or "median_deviation_pp" not in ir:
        return f"{head}: {wording}."
    if ir["verdict"] == "inconclusive":
        return (f"{head}, the methods still disagree on the direction "
                f"({pp_range(ir['lowest_pp'], ir['highest_pp'])}), so no conclusion is possible.")
    agree = f"all {methods} methods agree" if ir.get("same_sign") else "the methods agree on the median"
    return f"{head}, {agree}: {wording}, median {signed_pp(ir['median_deviation_pp'])}."


def status(result: dict) -> Status:
    """From one assess_unit result (single window). Refusals are grey, other tool errors red."""
    if not result.get("ok"):
        err = result.get("error", {})
        if err.get("code") == "no_test_records":
            return Status("none", "No test data", "No steady test records",
                          sentence(plain_dates(err.get("message", ""))))
        return Status("fail", "Failed", "Not available", err.get("message", ""))
    d = result["data"]
    verdict = d["verdict"]
    tone, chip = CHIP[verdict]
    th = d["thresholds"]                            # the same fill as prompts._verdict_lines()
    wording = prompts.VERDICT_WORDING[verdict].format(band=th["band_pp"], min_records=th["min_records"])
    reason = wording[0].upper() + wording[1:] + "."
    line = SHORT_LINE[verdict]
    note = in_range = ""
    if d["unconfirmed"]:
        line += " · unconfirmed"
        note = "Unconfirmed: most records are outside the training range, where every method's error is larger."
        if verdict == "inconclusive":
            # the methods disagree because the unit runs where no model was trained: say so, neutrally
            tone, chip = "neutral", "Outside training range"
    ir = d.get("in_range")
    if ir:
        in_range = in_range_sentence(ir, th, len(d.get("ensemble", [])) or 8)
        short = IN_RANGE_SHORT[ir["verdict"]]
        if "median_deviation_pp" in ir and ir["verdict"] != "inconclusive":
            short += f", {signed_pp(ir['median_deviation_pp'])}"
        line = f"In range: {short}"
    return Status(tone, chip, line, reason, note, in_range)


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
