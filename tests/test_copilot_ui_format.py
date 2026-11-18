"""Tests for copilot/ui_format.py: display rounding, dates, names, and status/tiles drawn from real
assess_unit results. No window, no network.

    uv run --locked --with pytest python -m pytest tests/ -v
"""
import pytest

from copilot import prompts, tools, ui_format as f

B = tools.assess_unit("B")
D = tools.assess_unit("D")


@pytest.mark.parametrize("x, text", [(1.918, "+1.9 pp"), (-0.6655, "-0.7 pp"), (3.932, "+3.9 pp"),
                                     (-0.04, "0.0 pp"), (0.0, "0.0 pp"), (-1.691, "-1.7 pp")])
def test_signed_pp(x, text):
    assert f.signed_pp(x) == text


def test_range_percent_names():
    assert f.pp_range(-0.6655, 3.932) == "-0.7 to +3.9 pp"
    assert f.percent(0.546) == "55%" and f.percent(0.7234) == "72%" and f.percent(1) == "100%"
    assert f.display_name("head_ft_lbf_lbm") == "polytropic head" and f.display_name("eff_poly") == \
        "polytropic efficiency" and f.display_name("speed_rpm") == "speed" and f.display_name("x") == "x"


def test_dates():
    assert f.short_date("2020-07-06 00:00:00") == "6 Jul 2020"
    assert f.period("2020-07-06 00:00:00", "2020-11-20 00:00:00") == "6 Jul to 20 Nov 2020"
    assert f.period("2020-12-30 12:00:00", "2021-01-02") == "30 Dec 2020 to 2 Jan 2021"
    assert f.period("2020-10-02 00:00:00", "2020-10-02 12:00:00") == "2 Oct 2020"


def test_unit_b_card_matches_the_tool_result():
    ev = B["data"]["evidence"]
    assert f.unit_period(B) == "Unit B · 6 Jul to 20 Nov 2020"
    labels = [t[0] for t in f.tiles(B)]
    values = {t[0]: t[1] for t in f.tiles(B)}
    assert labels == ["Method range", "Median deviation", "Test records", "Outside training range"]
    assert values["Method range"] == f.pp_range(ev["lowest_pp"], ev["highest_pp"])
    assert values["Median deviation"] == f.signed_pp(ev["median_deviation_pp"])
    assert values["Test records"] == str(ev["n"])
    assert values["Outside training range"] == f.percent(ev["outside_training_range_share"])
    assert f.outside_note(B) == "polytropic head: 87, speed: 17"     # flow has 0, so it is left out


def test_status_uses_the_existing_verdict_and_wording():
    s = f.status(B)
    assert (s.tone, s.chip) == ("neutral", "Outside training range") and s.line == "In range: below expected, +1.9 pp"
    assert prompts.VERDICT_WORDING["inconclusive"] in s.reason.lower()
    expected = {"A": "good", "B": "neutral", "C": "good", "D": "none", "E": "neutral"}
    assert {u: f.status(tools.assess_unit(u)).tone for u in "ABCDE"} == expected


def test_refusal_and_failure():
    s = f.status(D)
    assert (s.tone, s.chip, s.line) == ("none", "No test data", "No steady test records")
    assert s.reason == f.sentence(f.plain_dates(D["error"]["message"])) and f.tiles(D) == []
    bad = tools.assess_unit("F")
    assert f.status(bad).tone == "fail" and f.tiles(bad) == []


def test_too_few_records_shows_only_the_count():
    r = {"ok": True, "data": {"unit": "A", "verdict": "too_few_records", "unconfirmed": False,
                              "thresholds": {"min_records": 10, "band_pp": 1.0}, "evidence": {"n": 4}}}
    assert f.tiles(r) == [("Test records", "4", "")]
    assert "fewer than 10" in f.status(r).reason


def test_card_result_picks_the_window_verdict_or_refusal():
    monthly = tools.assess_unit("B", bucket="month")
    summary = tools.unit_summary("B")
    assert f.card_result([summary, B, monthly]) is B
    assert f.card_result([D]) is D
    assert f.card_result([summary]) is None and f.card_result([]) is None


def test_plain_dates_and_sentence():
    assert f.plain_dates("last steady 2019-07-07 12:00:00, ends 2020-11-20 00:00:00 or 2020-10-02") == \
        "last steady 7 Jul 2019, 12:00, ends 20 Nov 2020 or 2 Oct 2020"
    assert f.sentence("unit D has none") == "Unit D has none" and f.sentence("") == ""
    assert f.status(D).reason.startswith("Unit D has no expected-efficiency values")
    assert "7 Jul 2019, 12:00" in f.status(D).reason and "2019-07-07" not in f.status(D).reason


def test_in_range_line_and_sentence():
    s = f.status(B)
    ir = B["data"]["in_range"]
    assert s.in_range == (f"On the {ir['n']} of {ir['n_window']} records inside the training range, all 8 methods "
                          f"agree: {prompts.VERDICT_WORDING['below_expected']}, median {f.signed_pp(ir['median_deviation_pp'])}.")
    e = f.status(tools.assess_unit("E"))
    assert e.line == "In range: methods disagree" and "still disagree on the direction" in e.in_range
    assert e.in_range.count("disagree") == 1
    a = f.status(tools.assess_unit("A"))
    assert a.in_range == "" and a.chip == "Better than expected"            # confirmed: unchanged


def test_inconclusive_inside_the_range_is_no_consensus():
    r = {"ok": True, "data": {"unit": "X", "verdict": "inconclusive", "unconfirmed": False,
                              "thresholds": {"min_records": 10, "band_pp": 1.0}, "evidence": {"n": 40}}}
    assert (f.status(r).tone, f.status(r).chip) == ("neutral", "No consensus")


def test_every_chip_status_can_return_is_listed():
    seen = {f.status(tools.assess_unit(u)).chip for u in "ABCDEF"}
    assert seen <= set(f.ALL_CHIPS)
