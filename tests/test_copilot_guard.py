"""Tests for copilot/guard.py, the number check. No LLM involved.

    uv run --with pytest python -m pytest tests/ -v
"""
import pytest

from copilot import guard, tools

SUMMARY_B = {"ok": True, "data": {"mean_deviation_pp": 3.285, "max_spread_pp": 15.886,
                                  "mean_measured_eff": 0.774, "ensemble": ["a"] * 8,
                                  "max_spread_at": "2020-10-02 00:00:00"},
             "sources": {"files": [], "rules": ["F6", "F7"], "timestamps": ["2020-10-02 00:00:00"]}}


def check(answer, results=(SUMMARY_B,), question=""):
    return guard.check_answer(answer, list(results), question)


def test_the_example_from_the_plan():
    r = check("Unit B runs 3.3 pp below expectation, with methods differing by up to 15.9 pp, "
              "and it dropped 5.1 pp in October.")
    assert r["unsupported"] == ["5.1"] and not r["ok"]
    assert r["numbers_checked"] == 3


@pytest.mark.parametrize("answer", [
    "Mean deviation 3.285 pp.",                 # exact
    "Mean deviation 3.29 pp.",                  # rounded
    "Mean deviation 3.28 pp.",                  # 3.285 is 3.28499... as a float
    "Mean deviation about 3 pp.",               # low precision
    "Measured efficiency averaged 77.4%.",      # fraction written as percent
    "All 8 methods agree.",                     # list length
    "Spread reached 15.9 pp on 2020-10-02 at 00:00.",
])
def test_supported(answer):
    assert check(answer)["ok"], check(answer)


@pytest.mark.parametrize("answer", [
    "See rule F6 and cause C2.",
    "Data from 1 July 2020 to October 2020.",
    "On July 6 and on 2020-10-02 12:00:00, also 2020-10.",
    "In 2020 the unit ran.",
])
def test_exempt_text_has_no_numbers(answer):
    r = check(answer, results=[{"timestamp": "2020-10-02 12:00:00"}])     # the ISO date is known
    assert r["ok"] and r["numbers_checked"] == 0


def test_sign_and_unicode_minus():
    res = [{"data": {"median_deviation_pp": -1.969}}]
    assert check("A runs 1.97 pp better than expected.", res)["ok"]
    assert check("Median deviation −1.97 pp.", res)["ok"]


def test_thousands_separator():
    res = [{"data": {"window_mean": 23872.35, "training_min": 24495.411}}]
    assert check("Head averaged 23,872 against a training minimum of 24,495 ft·lbf/lbm.", res)["ok"]
    assert check("Head averaged 23,000.", res)["unsupported"] == ["23,000"]


def test_numbers_in_result_strings():
    d = tools.unit_summary("D")
    assert check("Unit D's 3 test-period records were flagged unsteady; its last steady record "
                 "is 2019-07-07 12:00:00.", [d])["ok"]


def test_question_numbers_are_allowed():
    assert check("Yes, a 2 pp drop would exceed the band.", results=[], question="Is a 2 pp drop big?")["ok"]
    assert not check("Yes, a 2 pp drop would exceed the band.", results=[])["ok"]


def test_no_results_means_no_numbers():
    assert check("B is 4.3 pp below.", results=[])["unsupported"] == ["4.3"]


def test_zero_and_one_always_pass():
    assert check("Between 0 and 1.", results=[])["ok"]


def test_real_answer_from_assess_unit():
    r = tools.assess_unit("B", start="2020-10-01", end="2020-11-30")
    answer = ("All 8 methods put unit B below expectation from October (median 3.59 pp, range 0.51 "
              "to 7.08 pp), but this is unconfirmed: head averaged 23,872 ft·lbf/lbm, under the "
              "training minimum of 24,495, in 68 of 94 records. Unsteady records fell from 23% to 7%.")
    result = check(answer, [r])
    assert result["ok"], result
    bad = check(answer.replace("3.59", "4.59"), [r])
    assert bad["unsupported"] == ["4.59"]


# ---------------------------------------------------------------- dates
def test_iso_date_must_come_from_results():
    res = [tools.unit_summary("E")]                    # last record 2020-12-11
    assert check("E's data runs to 2020-12-11.", res)["ok"]
    r = check("E's data runs to 2020-11-30.", res)
    assert r["unsupported"] == ["2020-11-30"] and r["dates_checked"] == 1


def test_date_in_question_is_allowed():
    assert check("From 2020-10-01 on, B ...", results=[], question="How is B since 2020-10-01?")["ok"]


def test_dates_in_words_are_not_checked():
    """The known gap: written as words, a date is not checked (the prompt covers it)."""
    r = check("Data up to November 2020.", results=[])
    assert r["ok"] and r["dates_checked"] == 0


def test_messages():
    assert "5.1" in guard.rewrite_request(["5.1"])
    assert "5.1" in guard.warning_text(["5.1"])


def test_markdown_numbering_is_not_a_number():
    text = "### 2. Mechanical health\n3) Check the seals\n  12. last item\n- 4. nested"
    assert guard.numbers_in(text) == []
    # a number that only looks like a list item mid-line, or a decimal at line start, is still read
    assert [v for _, v, _ in guard.numbers_in("deviation 2. pp\n3.59 pp")] == [2.0, 3.59]
