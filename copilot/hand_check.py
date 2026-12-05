"""Scores the last full eval run against the hand-labelled cases in llm/hand_labels.csv.

    uv run --locked python -m copilot hand-check

No LLM call: it reads copilot/eval_results.json (written by `python -m copilot eval`) and the
labels, and writes llm/hand_check.json. Run the full eval first, so every labelled case has an answer.

Why a second check: eval_score.py takes each case's right answer from the tools when the eval runs,
so it can only find the LLM disagreeing with the tools. The labels are typed in and checked by a
person, so they also catch a tool or an expectation that is wrong. A label counts as checked only
when its checked_by column is filled in; the summary reports how many are.

Columns of llm/hand_labels.csv (blank = not checked for that case):
  expected_action       answer, refuse (eval_score.refused finds a refusal) or clarify (asks a
                        question back and gives no verdict)
  expected_tool         a tool the copilot must call
  expected_verdict      verdict names separated by ";" (the whole window and, for unconfirmed
                        windows, the in-range records); "none" means no verdict wording at all
  expected_unconfirmed  yes or no: the "unconfirmed" sentence is there
  expected_causes       yes or no: a labelled cause list (Model limitation / Possible cause) is there
  must_mention          items separated by ";", alternatives within an item by "|". A number matches
                        at the precision the answer writes it, a YYYY-MM-DD date also matches
                        "20 November 2020", anything else is a case-insensitive phrase
  must_not_mention      phrases separated by ";"
"""
import csv
import json
import re

import common
from copilot import eval_run, eval_score, prompts

LABELS_CSV = common.ROOT / "llm" / "hand_labels.csv"
OUT_JSON = common.ROOT / "llm" / "hand_check.json"
NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FIELDS = ("action", "tool", "verdict", "unconfirmed", "causes", "mention", "not_mention")


def read_labels(path=LABELS_CSV) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _items(cell: str) -> list[str]:
    return [i.strip() for i in (cell or "").split(";") if i.strip()]


def mentions(text: str, item: str) -> bool:
    """One must_mention item: any of its |-separated alternatives is in the text."""
    for alt in (a.strip() for a in item.split("|")):
        if NUMBER.match(alt) and eval_score.mentions_number(text, float(alt)):
            return True
        if DATE.match(alt) and eval_score.mentions_date(text, alt):
            return True
        if alt.lower() in eval_score._norm(text):
            return True
    return False


def check_case(label: dict, row: dict) -> dict:
    """Every filled-in label column against one eval row. Each result is True, False or None (blank)."""
    text = row["turns"][-1]["answer"] or ""
    error = row["turns"][-1]["error"]
    t = eval_score._norm(text)
    verdicts = eval_score._verdict_words(text)
    out = dict.fromkeys(FIELDS)
    misses = []

    action = label["expected_action"].strip()
    if action == "refuse":
        out["action"] = eval_score.refused(text)
    elif action == "clarify":
        out["action"] = "?" in text and not verdicts
    elif action == "answer":
        out["action"] = bool(text) and not error
    if label["expected_tool"].strip():
        out["tool"] = label["expected_tool"].strip() in row["tool_calls"]
    if label["expected_verdict"].strip():
        want = set() if label["expected_verdict"].strip() == "none" else set(_items(label["expected_verdict"]))
        out["verdict"] = verdicts == want
        if not out["verdict"]:
            misses.append(f"verdict: expected {sorted(want) or 'none'}, found {sorted(verdicts) or 'none'}")
    if label["expected_unconfirmed"].strip():
        out["unconfirmed"] = (prompts.UNCONFIRMED_CORE in t) == (label["expected_unconfirmed"].strip() == "yes")
    if label["expected_causes"].strip():
        listed = prompts.MODEL_LIMITATION.lower() in t or prompts.POSSIBLE_CAUSE.lower() in t
        out["causes"] = listed == (label["expected_causes"].strip() == "yes")
    must = _items(label["must_mention"])
    if must:
        missing = [i for i in must if not mentions(text, i)]
        out["mention"] = not missing
        misses += [f"missing: {i}" for i in missing]
    banned = _items(label["must_not_mention"])
    if banned:
        found = [p for p in banned if p.lower() in t]
        out["not_mention"] = not found
        misses += [f"says: {p}" for p in found]
    for name in ("action", "tool", "unconfirmed", "causes"):
        if out[name] is False:
            misses.append(name)
    return {"id": label["case_id"], "checked_by": label["checked_by"].strip(),
            "agrees": all(v is not False for v in out.values()), "fields": out, "misses": misses}


def summarise(results: list[dict], unlabelled: list[str], missing_rows: list[str]) -> dict:
    by_field = {}
    for name in FIELDS:
        vals = [r["fields"][name] for r in results if r["fields"][name] is not None]
        by_field[name] = [sum(vals), len(vals)]
    checked = [r for r in results if r["checked_by"]]
    return {
        "labelled_cases": len(results),
        "checked_by_a_person": len(checked),
        "agree": [sum(r["agrees"] for r in results), len(results)],
        "agree_on_person_checked": [sum(r["agrees"] for r in checked), len(checked)],
        "by_field": by_field,
        "eval_cases_without_label": unlabelled,
        "labels_without_eval_row": missing_rows,
    }


def run(labels: list[dict], report: dict) -> dict:
    rows = {r["id"]: r for r in report["rows"]}
    results = [check_case(lab, rows[lab["case_id"]]) for lab in labels if lab["case_id"] in rows]
    missing_rows = [lab["case_id"] for lab in labels if lab["case_id"] not in rows]
    unlabelled = sorted(set(rows) - {lab["case_id"] for lab in labels})
    return {"eval_run": report.get("run_id") or report.get("when"), "model": report.get("model"),
            "summary": summarise(results, unlabelled, missing_rows), "cases": results}


def main(argv: list[str]) -> int:
    report = json.loads(eval_run.FULL_JSON.read_text(encoding="utf-8"))
    out = run(read_labels(), report)
    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    s = out["summary"]
    print(f"Eval run {out['eval_run']}, model {out['model']}")
    print(f"Agree with the hand labels: {s['agree'][0]}/{s['agree'][1]} cases "
          f"({s['agree_on_person_checked'][0]}/{s['agree_on_person_checked'][1]} on labels a person checked)")
    for name, (p, n) in s["by_field"].items():
        print(f"  {name:<12} {p}/{n}")
    if s["checked_by_a_person"] < s["labelled_cases"]:
        print(f"WARNING: only {s['checked_by_a_person']}/{s['labelled_cases']} labels have checked_by filled in.")
    if s["labels_without_eval_row"]:
        print(f"No eval answer for: {', '.join(s['labels_without_eval_row'])} (run the full eval)")
    for r in out["cases"]:
        if not r["agrees"]:
            print(f"  DISAGREES {r['id']}: {'; '.join(r['misses'])}")
    print(f"Written to {OUT_JSON.relative_to(common.ROOT).as_posix()}")
    return 0
