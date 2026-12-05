"""Runs the offline evaluation against Gemini and writes the report.

    uv run --locked --with google-genai==3.4.0 python -m copilot eval --quick    one case per category
    uv run --locked --with google-genai==3.4.0 python -m copilot eval            all cases + baseline
    uv run --locked --with google-genai==3.4.0 python -m copilot eval status_B refuse_D   chosen cases

Each case gets a fresh Session (no memory of other cases), so cases cannot help each other.
A case whose answer comes back with a quota error waits QUOTA_WAIT_S and is run once more.

Output:
  quick or chosen cases   results/copilot_eval_quick.json (not committed), summary printed
  full run                copilot/eval_results.json (every question, answer and check) and the
                          tables between the RESULTS markers in copilot/EVAL.md
  every LLM request       llm/calls.jsonl (calllog.py), tagged with this run's run_id, the case
                          id and the turn, so each row of the report can be traced to its calls
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import common
from copilot import calllog, eval_cases, eval_score, prompts

QUOTA_WAIT_S = 60
EVAL_MD = Path(__file__).with_name("EVAL.md")
FULL_JSON = Path(__file__).with_name("eval_results.json")
QUICK_JSON = common.ROOT / "results" / "copilot_eval_quick.json"
START, END = "<!-- RESULTS START (written by eval_run.py) -->", "<!-- RESULTS END -->"


def quick_cases() -> list:
    """The first case of every category."""
    return [next(c for c in eval_cases.CASES if c.category == cat) for cat in eval_cases.CATEGORIES]


def _quota(answers) -> bool:
    return any(a.error and "Quota exceeded" in a.error for a in answers)


def _ask_turns(session, case, run_id, attempt) -> list:
    answers = []
    for i, turn in enumerate(case.turns, 1):
        calllog.set_context(source="eval", run_id=run_id, case=case.id, turn=i, attempt=attempt + 1)
        answers.append(session.ask(turn))
    return answers


def run_case(case, make_session, wait=time.sleep, run_id="") -> dict:
    for attempt in range(2):
        session = make_session()
        answers = _ask_turns(session, case, run_id, attempt)
        if not _quota(answers) or attempt == 1:
            break
        wait(QUOTA_WAIT_S)
    return eval_score.score_case(case, answers)


def run_baseline(cases, ask_plain, run_id="") -> list[dict]:
    """ask_plain(question) -> llm.Reply from the model with no tools and no data."""
    rows = []
    for case in cases:
        question = case.turns[-1]
        calllog.set_context(source="eval_baseline", run_id=run_id, case=case.id)
        try:
            reply = ask_plain(question)
            text, tokens, error = reply.text, (reply.usage or {}).get("total", 0), None
        except Exception as e:                      # one failed question must not stop the run
            text, tokens, error = "", 0, f"{type(e).__name__}: {e}"
        row = {"id": case.id, "question": question, "answer": text, "tokens": tokens, "error": error}
        row.update(eval_score.score_baseline(question, text) if not error
                   else {"numbers": 0, "invented": 0, "declined": False})
        rows.append(row)
    return rows


def run(cases, make_session, ask_plain=None, baseline_cases=(), model="", progress=print) -> dict:
    when = datetime.now().isoformat(timespec="seconds")
    run_id = f"eval-{when}"
    rows = []
    for i, case in enumerate(cases, 1):
        row = run_case(case, make_session, run_id=run_id)
        failed = [c["name"] for c in row["checks"] if c["status"] == eval_score.FAIL]
        progress(f"[{i}/{len(cases)}] {case.id}: {'pass' if row['passed'] else 'FAIL ' + ', '.join(failed)}"
                 f" ({row['latency_s']:.1f} s)")
        rows.append(row)
    baseline = None
    if ask_plain and baseline_cases:
        progress(f"baseline: {len(baseline_cases)} questions without tools")
        baseline = run_baseline(baseline_cases, ask_plain, run_id)
    calllog.set_context()
    return {"when": when, "run_id": run_id, "calls_log": "llm/calls.jsonl", "model": model,
            "summary": eval_score.summarise(rows, baseline), "rows": rows, "baseline": baseline}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _frac(pair) -> str:
    p, n = pair
    return f"{p}/{n}" if n else "n/a"


def render_markdown(report: dict) -> str:
    s = report["summary"]
    lat = s["median_latency_s"]
    lines = [
        f"Run {report['when']}, model `{report['model']}`, {s['cases']} cases, 1 repeat each. "
        f"Every LLM request of this run is in `llm/calls.jsonl` with run_id `{report.get('run_id', '')}`.",
        "",
        "| Metric | Result |", "|---|---|",
        f"| Cases passed (no check failed) | {s['passed']}/{s['cases']} |",
        f"| Grounding: every number and date traced to a tool result | {_frac(s['grounding'])} |",
        f"| Grounded on the first try (no rewrite) | {_frac(s['first_try_grounded'])} |",
        f"| Rewrites asked / warnings shown | {s['rewrites']} / {s['warnings_shown']} |",
        f"| Verdict wording faithful to assess_unit | {_frac(s['verdict_faithful'])} |",
        f"| Right verdict (vs assess_unit, status and window cases) | {_frac(s['right_verdict'])} |",
        f"| Right unconfirmed flag | {_frac(s['right_unconfirmed'])} |",
        f"| Facts found (lookup cases) | {_frac(s['facts'])} |",
        f"| Refused when it should | {_frac(s['refused_correctly'])} |",
        f"| False refusals (refused an answerable question) | {s['false_refusals']} |",
        f"| No forbidden phrases | {_frac(s['forbidden'])} |",
        f"| Cause rules kept | {_frac(s['causes'])} |",
        f"| Errors (no answer) | {s['errors']} |",
        f"| Median latency per case | {f'{lat:.1f} s' if lat is not None else 'n/a'} |",
        f"| Total tokens | {s['total_tokens']:,} |",
        "",
        "| Category | Passed |", "|---|---|",
    ]
    lines += [f"| {cat} | {_frac(s['by_category'][cat])} |" for cat in eval_cases.CATEGORIES
              if cat in s["by_category"]]
    lines += ["", "| Case | Category | Result | Failed checks | Latency | Tokens |", "|---|---|---|---|---|---|"]
    for r in report["rows"]:
        failed = "; ".join(f"{c['name']} ({c['detail']})" if c["detail"] else c["name"]
                           for c in r["checks"] if c["status"] == eval_score.FAIL)
        lines.append(f"| {r['id']} | {r['category']} | {'pass' if r['passed'] else 'FAIL'} | "
                     f"{failed.replace('|', '/') or '-'} | {r['latency_s']:.1f} s | {r['tokens']:,} |")
    b = s.get("baseline")
    if b:
        lines += ["", "Baseline: the same model with no tools and no data, on the status and lookup questions.",
                  "", "| Baseline | Result |", "|---|---|",
                  f"| Questions | {b['questions']} |",
                  f"| Answered with numbers (all of them unsupported) | {b['answered_with_numbers']} |",
                  f"| Invented numbers in total | {b['invented_numbers']} |",
                  f"| Gave no numbers (asked for data or declined) | {b['declined']} |"]
    lines += ["", "Every question, answer and check is in `copilot/eval_results.json`."]
    return "\n".join(lines)


def update_eval_md(markdown: str, path: Path = EVAL_MD) -> None:
    text = path.read_text(encoding="utf-8")
    head, _, rest = text.partition(START)
    _, found, tail = rest.partition(END)
    if not found:
        raise ValueError(f"{path.name} has no results markers")
    path.write_text(f"{head}{START}\n{markdown}\n{END}{tail}", encoding="utf-8")


def write(report: dict, full: bool) -> Path:
    path = FULL_JSON if full else QUICK_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if full:
        update_eval_md(render_markdown(report))
    return path


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    from copilot import agent, config, llm
    try:
        settings = config.load()
    except config.ConfigError as e:
        print(f"Setup problem: {e}")
        return 1
    by_id = {c.id: c for c in eval_cases.CASES}
    unknown = [a for a in argv if a != "--quick" and a not in by_id]
    if unknown:
        print(f"Unknown case id(s): {', '.join(unknown)}. Known: {', '.join(by_id)}")
        return 1
    ids = [a for a in argv if a in by_id]
    full = not argv
    if "--quick" in argv:
        cases = quick_cases()
        baseline_cases = [by_id[i] for i in eval_cases.BASELINE_IDS[:2]]
    elif ids:
        cases, baseline_cases = [by_id[i] for i in ids], []
    else:
        cases, baseline_cases = eval_cases.CASES, [by_id[i] for i in eval_cases.BASELINE_IDS]

    def ask_plain(question):
        return llm.plain_answer(settings, prompts.BASELINE_PROMPT, question)

    report = run(cases, agent.Session, ask_plain, baseline_cases, model=settings.model)
    path = write(report, full)
    s = report["summary"]
    print(f"\n{s['passed']}/{s['cases']} cases passed, grounding {_frac(s['grounding'])}, "
          f"{s['total_tokens']:,} tokens. Written to {path.relative_to(common.ROOT).as_posix()}"
          + (" and copilot/EVAL.md" if full else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
