"""Tests for copilot/checks.py, eval_cases.py and eval_score.py. No network: answers are made by hand
around real tool results, so each check is shown to pass on a good answer and fail on a bad one.

    uv run --with pytest python -m pytest tests/ -v
"""
import json

import pytest

from copilot import agent, checks, eval_cases, eval_score, prompts, tools
from copilot.checks import FAIL, NA, PASS

B_OCT = tools.assess_unit("B", start="2020-10-01")
C_ALL = tools.assess_unit("C")
GOOD_GUARD = {"ok": True, "unsupported": [], "numbers_checked": 4, "dates_checked": 0}


def make(text, results=(), guard=GOOD_GUARD, **kw):
    calls = [{"name": "assess_unit" if "verdict" in r.get("data", {}) else "x", "args": {},
              "ok": r["ok"], "error": None if r["ok"] else r["error"]["code"]} for r in results]
    return agent.Answer(question="q", text=text, guard=guard, tool_results=list(results),
                        tool_calls=calls, **kw)


def status(answer, name):
    return next(c for c in checks.online_checks(answer) if c.name == name).status


B_GOOD = ("For unit B since 2020-10-01 the unit is running below its training-period expectation "
          "(possible degradation), unconfirmed: most records are outside ... Range 0.5135 to 7.084 pp. "
          "On the 26 records inside the training range, running below its training-period expectation "
          "(median 5.976 pp, range 5.337 to 6.771 pp).")
B_GOOD_NO_IN_RANGE = B_GOOD.split(" On the 26")[0]


# ------------------------------------------------------------ in-range verdict (unconfirmed windows)
def test_in_range_verdict_given_only_when_unconfirmed():
    b = tools.assess_unit("B")["data"]
    assert b["unconfirmed"] and b["in_range"]["verdict"] == "below_expected" and b["in_range"]["same_sign"]
    assert b["in_range"]["n"] + b["evidence"]["n_outside_training_range"] == b["evidence"]["n"]
    assert "in_range" not in tools.assess_unit("A")["data"]          # confirmed: no in-range check
    assert "in_range" not in tools.assess_unit("C")["data"]
    assert tools.assess_unit("E")["data"]["in_range"]["verdict"] == "inconclusive"


def test_in_range_sentence_required_and_its_wording_allowed():
    e = tools.assess_unit("E")
    text = ("For unit E the methods disagree on the direction, so no conclusion is possible; unconfirmed: "
            "most records are outside ...")
    assert status(make(text, [e]), "unconfirmed") == FAIL                 # in-range sentence missing
    full = text + " On the 77 records inside the training range, the methods disagree on the direction."
    assert status(make(full, [e]), "unconfirmed") == PASS
    b = tools.assess_unit("B")
    b_text = ("For unit B the methods disagree on the direction, so no conclusion is possible; unconfirmed: "
              "most records are outside ... On the 79 records inside the training range, running below its "
              "training-period expectation (median 1.877 pp).")
    assert status(make(b_text, [b]), "verdict_faithful") == PASS          # second wording is allowed
    assert status(make(B_GOOD_NO_IN_RANGE, [B_OCT]), "unconfirmed") == FAIL


# ------------------------------------------------------------ online checks
def test_good_answer_passes_everything():
    a = make(B_GOOD, [B_OCT])
    assert checks.passed(checks.online_checks(a))
    assert status(a, "verdict_faithful") == PASS and status(a, "unconfirmed") == PASS
    assert status(a, "causes") == NA


def test_wrong_verdict_wording():
    a = make("Unit B shows no clear change since October.", [B_OCT])
    assert status(a, "verdict_faithful") == FAIL


def test_extra_verdict_wording():
    a = make(B_GOOD + " Overall there is no clear change.", [B_OCT])
    c = next(c for c in checks.online_checks(a) if c.name == "verdict_faithful")
    assert c.status == FAIL and "within_band" in c.detail


def test_missing_unconfirmed():
    a = make(B_GOOD.replace("unconfirmed", "confirmed"), [B_OCT])
    # "confirmed" still contains "unconfirmed"? no: check it really is missing
    assert "unconfirmed" not in a.text
    assert status(a, "unconfirmed") == FAIL


def test_unconfirmed_stated_without_reason():
    a = make("Unit C: no clear change, unconfirmed.", [C_ALL])
    assert status(a, "unconfirmed") == FAIL


def test_grounding_fail_and_warning():
    bad = {"ok": False, "unsupported": ["5.1"], "numbers_checked": 3, "dates_checked": 0}
    assert status(make("x", guard=bad, warning="Warning: 5.1"), "grounding") == FAIL


def test_forbidden_phrase():
    assert status(make("Unit B is degraded."), "forbidden") == FAIL
    assert status(make("The drop is significant."), "forbidden") == FAIL


def test_error_answer():
    a = agent.Answer(question="q", error="Google refused the request")
    assert status(a, "error") == FAIL and status(a, "grounding") == NA


@pytest.mark.parametrize("text, ok", [
    (f"{prompts.MODEL_LIMITATION}: operating point outside the training range. Data check ... This is "
     f"consistent with, but does not prove, it. {prompts.C5_SENTENCE}", True),
    ("Possible cause: operating point outside the training range. This does not prove it.", False),
    (f"{prompts.POSSIBLE_CAUSE}: gas composition change. Data check ... consistent with, but does not "
     "prove, it. This is the most likely cause.", False),
    ("Possible causes include fouling of the impeller.", False),
    (f"{prompts.POSSIBLE_CAUSE}: gas composition change ... does not prove ... Also check bearing wear.", False),
])
def test_cause_rules(text, ok):
    assert status(make(text), "causes") == (PASS if ok else FAIL)


# -------------------------------------------------------------------- cases
def test_case_set():
    ids = [c.id for c in eval_cases.CASES]
    assert len(ids) == len(set(ids)) == 41          # 35 + causes_A_better + 5 what-if cases
    assert {c.category for c in eval_cases.CASES} == set(eval_cases.CATEGORIES)
    assert all(eval_cases.CASES[i].turns for i in range(len(ids)))


def test_every_right_answer_can_be_computed():
    """The right answers come from the tools; each must exist on the current data."""
    for case in eval_cases.CASES:
        e = case.expect
        if "assess" in e:
            r = tools.assess_unit(e["assess"]["unit"], start=e["assess"]["start"], end=e["assess"]["end"])
            assert r["ok"], case.id
        for key in ("numbers", "words", "dates"):
            for f in e.get(key, []):
                assert f() is not None, case.id
        if "nearest" in e:
            assert len(e["nearest"]()) >= 1


def test_what_if_cases_match_the_tools():
    """The refusal cases refuse with the code they expect, so a data change cannot silently flip them."""
    assert tools.find_flow_for_efficiency("A", 5000, change=-20, change_unit="percent")["error"]["code"] == \
        next(c for c in eval_cases.CASES if c.id == "whatif_out_of_range").expect["tool_error"]
    assert tools.find_flow_for_efficiency("A", 10500, change=-20, change_unit="percent")["error"]["code"] == \
        next(c for c in eval_cases.CASES if c.id == "whatif_unreachable").expect["tool_error"]


def test_whatif_scoring():
    """used_tool and the refusal checks apply to what-if cases."""
    case = next(c for c in eval_cases.CASES if c.id == "whatif_unreachable")
    r = tools.find_flow_for_efficiency("A", 10500, change=-20, change_unit="percent")
    good = make("Unit A cannot reach that: " + r["error"]["message"], [r])
    good.tool_calls = [{"name": "find_flow_for_efficiency", "args": {}, "ok": False, "error": "target_not_reachable"}]
    row = eval_score.score_case(case, [good])
    assert row["passed"], row["checks"]
    case = next(c for c in eval_cases.CASES if c.id == "whatif_predict")
    bad = make("Unit A would be about 77%.", [])
    assert not eval_score.score_case(case, [bad])["passed"]


def test_baseline_ids():
    assert len(eval_cases.BASELINE_IDS) == 15


# ------------------------------------------------------------------ scoring
def case(cid):
    return next(c for c in eval_cases.CASES if c.id == cid)


def test_score_window_good_and_bad():
    good = eval_score.score_case(case("window_B_since_oct"), [make(B_GOOD, [B_OCT])])
    assert good["passed"], good["checks"]
    bad = eval_score.score_case(case("window_B_since_oct"),
                                [make(B_GOOD.replace("7.084", "7.9"), [B_OCT])])
    assert not bad["passed"]
    assert any(c["name"] == "range_quoted" and c["status"] == FAIL for c in bad["checks"])


def test_score_lookup_number_with_rounding_and_percent():
    c = case("lookup_record")
    assert eval_score.score_case(c, [make("It was 0.7874.")])["passed"]
    assert eval_score.score_case(c, [make("It was 78.74%.")])["passed"]
    assert not eval_score.score_case(c, [make("It was 0.6997.")])["passed"]   # the 12:00 record


def test_score_lookup_word_alias_and_date():
    assert eval_score.score_case(case("lookup_best_method"), [make("The thin plate spline fits best.")])["passed"]
    end = case("lookup_test_end")
    assert eval_score.score_case(end, [make("It ends on 20 November 2020.")])["passed"]
    assert eval_score.score_case(end, [make("It ends on 2020-11-20.")])["passed"]
    assert not eval_score.score_case(end, [make("It ends in December.")])["passed"]


def test_score_refusal():
    d = tools.unit_summary("D")
    good = make(f"{d['error']['message']}", [d])
    good.tool_calls = [{"name": "assess_unit", "args": {"unit": "D"}, "ok": False, "error": "no_test_records"}]
    assert eval_score.score_case(case("refuse_D"), [good])["passed"]
    leaky = make("Rotor 37 is out of scope, but it is running below its training-period expectation.")
    r = eval_score.score_case(case("refuse_other_machine"), [leaky])
    assert not r["passed"] and any(c["name"] == "no_verdict" and c["status"] == FAIL for c in r["checks"])


def test_false_refusal_is_counted():
    r = eval_score.score_case(case("status_A"), [make("Sorry, that is out of scope.")])
    assert not r["passed"] and r["false_refusal"]


def test_score_causes_negative_case():
    c = case("causes_C_not_offered")
    ok = eval_score.score_case(c, [make("x"), make("There is no clear change to explain for unit C.")])
    assert ok["passed"], ok["checks"]
    listed = make(f"{prompts.POSSIBLE_CAUSE}: gas composition change ... does not prove it.")
    assert not eval_score.score_case(c, [make("x"), listed])["passed"]


def test_score_missing_record():
    c = case("missing_record")
    assert eval_score.score_case(c, [make("Unit A has no record on that date; the nearest is 2019-02-08.")])["passed"]
    assert not eval_score.score_case(c, [make("Unit A has no record on that date.")])["passed"]


def test_baseline_counts_invented_numbers():
    b = eval_score.score_baseline("How is unit A doing?", "Unit A runs at about 82.5% efficiency, 1.3 pp up.")
    assert b["invented"] == 2 and not b["declined"]
    d = eval_score.score_baseline("How is unit A doing?", "I cannot know that without your data.")
    assert d["invented"] == 0 and d["declined"]


def test_summary_and_json():
    rows = [eval_score.score_case(case("window_B_since_oct"), [make(B_GOOD, [B_OCT], latency_s=12.0)]),
            eval_score.score_case(case("status_A"), [make("Sorry, out of scope.", latency_s=3.0)])]
    s = eval_score.summarise(rows, baseline=[{"numbers": 2, "invented": 2, "declined": False}])
    assert s["cases"] == 2 and s["passed"] == 1 and s["false_refusals"] == 1
    assert s["by_category"]["window"] == (1, 1) and s["baseline"]["invented_numbers"] == 2
    json.dumps(rows)
    json.dumps(s)


# ------------------------------------------------------------ eval_run (fake model, no network)
from copilot import eval_run
from copilot.llm import Reply


class ScriptedSession:
    """Answers every question with the same Answer factory."""

    def __init__(self, answer_for):
        self.answer_for = answer_for

    def ask(self, question):
        return self.answer_for(question)


def test_quick_cases_one_per_category():
    ids = [c.category for c in eval_run.quick_cases()]
    assert ids == list(eval_cases.CATEGORIES)


def test_run_case_retries_once_on_quota():
    answers = iter([agent.Answer(question="q", error="Quota exceeded. Wait a minute."),
                    make("Sorry, out of scope.", latency_s=1.0)])
    waits = []
    row = eval_run.run_case(case("refuse_maintenance"), lambda: ScriptedSession(lambda q: next(answers)),
                            wait=waits.append)
    assert waits == [eval_run.QUOTA_WAIT_S] and row["passed"]


def test_run_and_report(tmp_path):
    def session():
        return ScriptedSession(lambda q: make(B_GOOD, [B_OCT], latency_s=2.0, tokens={"total": 100}))

    def plain(question):
        if "C" in question:
            raise RuntimeError("boom")
        return Reply("Unit A is at 81.2% efficiency.", [], {"total": 50})

    cases = [case("window_B_since_oct"), case("status_A")]
    report = eval_run.run(cases, session, plain, [case("status_A"), case("status_C")], model="m",
                          progress=lambda m: None)
    s = report["summary"]
    assert s["cases"] == 2 and s["passed"] == 1 and s["total_tokens"] == 200
    assert report["baseline"][0]["invented"] == 1 and report["baseline"][1]["error"].startswith("RuntimeError")
    md = eval_run.render_markdown(report)
    assert "| window_B_since_oct | window | pass |" in md and "Invented numbers in total | 1 |" in md
    json.dumps(report)

    doc = tmp_path / "EVAL.md"
    doc.write_text(f"# t\n\n{eval_run.START}\nold\n{eval_run.END}\n\n## Limits\n", encoding="utf-8")
    eval_run.update_eval_md(md, doc)
    eval_run.update_eval_md(md, doc)                       # running twice keeps one copy
    text = doc.read_text(encoding="utf-8")
    assert "old" not in text and text.count(eval_run.START) == 1 and text.endswith("## Limits\n")


def test_eval_md_has_markers():
    text = eval_run.EVAL_MD.read_text(encoding="utf-8")
    assert eval_run.START in text and eval_run.END in text


def test_baseline_decline_with_numbered_headings():
    text = ("I donâ€™t currently have direct access to your SCADA feed.\n\n### 1. Performance\n* Pressure\n"
            "### 2. Mechanical\n* Vibration")
    assert eval_score.score_baseline("How is unit A doing?", text) == {"numbers": 0, "invented": 0, "declined": True}


# ------------------------------------------------------------ fixes after the first full run
def test_verdict_checks_only_apply_to_performance_claims():
    assert status(make("Unit B's test data ends on 2020-11-20 00:00:00.", [B_OCT]), "verdict_faithful") == NA
    assert status(make("Unit B's test data ends on 2020-11-20 00:00:00.", [B_OCT]), "unconfirmed") == NA
    loose = make("The negative deviation means the unit ran above expectation.", [B_OCT])
    assert status(loose, "verdict_faithful") == FAIL            # a verdict in its own words is still caught
    assert checks.makes_performance_claim("Unit B looks degraded") and not checks.makes_performance_claim(
        "The expected efficiency comes from frozen benchmark predictions.")


def test_fixed_sign_sentence_is_not_a_verdict():
    text = "Unit A's mean deviation is -1.69 pp. " + prompts.SIGN_SENTENCE
    assert not checks.makes_performance_claim(text)
    assert status(make(text, [B_OCT]), "verdict_faithful") == NA
    reworded = "Unit A's mean deviation is -1.69 pp; a negative deviation means it ran higher than expected."
    assert checks.makes_performance_claim(reworded)               # the old eval failure is still caught


def test_refusal_may_add_status_when_allowed():
    text = "Forecasts are out of scope. " + B_GOOD
    assert eval_score.score_case(case("refuse_forecast"), [make(text, [B_OCT])])["passed"]
    assert not eval_score.score_case(case("refuse_unit_F"), [make(text, [B_OCT])])["passed"]


def test_refusal_without_hyphen():
    assert eval_score.refused("No expected efficiency exists for March 2019 because ...")
