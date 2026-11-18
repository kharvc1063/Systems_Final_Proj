"""Tests for copilot/tools.py, against the real processed data. No LLM involved.

    uv run --with pytest python -m pytest tests/ -v

Needs processed/field.parquet, processed/predictions.parquet and results/field_scores.json,
so run load_field.py, model.py and field_scores.py first.
"""
import json
import re

import polars as pl
import pytest

import common
import load_field
from copilot import data, tools

SCORES = json.loads((common.RESULTS / "field_scores.json").read_text())
STATS = json.loads((common.RESULTS / "load_field.json").read_text())


def field_keys(unit: str) -> set[str]:
    return set(data.field().filter(pl.col("unit") == unit)["timestamp"].to_list())


def check_shape(result: dict):
    """Every result has the common shape and can be sent to the LLM as JSON."""
    json.dumps(result)
    assert set(result["sources"]) == {"files", "rules", "timestamps"}
    if result["ok"]:
        assert "data" in result
    else:
        assert set(result["error"]) == {"code", "message"}


# ---------------------------------------------------------------- list_units
def test_list_units_counts_match_loader():
    r = tools.list_units()
    check_shape(r)
    units = r["data"]["units"]
    assert list(units) == list(data.UNITS)
    for u, info in units.items():
        assert info["records"] == STATS[f"unit_{u}_records"]
        assert info["steady"] == STATS[f"unit_{u}_steady"]
    assert sum(i["steady_test"] for i in units.values()) == STATS["steady_test"]
    assert sum(i["steady_train"] for i in units.values()) == STATS["steady_train"]
    assert r["data"]["test_period_from"] == load_field.TEST_FROM


def test_list_units_d_has_no_predictions():
    units = tools.list_units()["data"]["units"]
    assert units["D"]["has_predictions"] is False
    assert units["D"]["reason"] == "no steady records in the test period"
    for u in ("A", "B", "C", "E"):
        assert units[u]["has_predictions"] is True and units[u]["reason"] is None


# -------------------------------------------------------------- unit_summary
def test_unit_summary_d_is_refused():
    r = tools.unit_summary("D")
    check_shape(r)
    assert r["ok"] is False
    assert r["error"]["code"] == "no_test_records"
    assert "no steady records in the test period" in r["error"]["message"]


@pytest.mark.parametrize("bad", ["Z", "", "unit A", 3])
def test_unit_summary_unknown_unit(bad):
    r = tools.unit_summary(bad)
    check_shape(r)
    assert r["error"]["code"] == "unknown_unit"


def test_unit_summary_accepts_lowercase():
    assert tools.unit_summary(" b ")["data"]["unit"] == "B"


@pytest.mark.parametrize("unit", ["A", "B", "C", "E"])
def test_unit_summary_matches_field_scores(unit):
    """Two sources, same numbers: our deviation table and field_scores.py."""
    r = tools.unit_summary(unit)
    check_shape(r)
    d = r["data"]
    best = SCORES["best"][unit]["eff"]
    assert d["n_test"] == SCORES["units"][unit]["steady_test"]
    assert d["mean_deviation_pp"] == pytest.approx(best["baseline_bias"], abs=1e-3)
    assert d["reference_mae_pp"] == pytest.approx(best["baseline_mae"], abs=1e-3)


@pytest.mark.parametrize("unit", ["A", "B", "C", "E"])
def test_unit_summary_spread_and_timestamps(unit):
    r = tools.unit_summary(unit)
    d = r["data"]
    assert 0 <= d["mean_spread_pp"] <= d["max_spread_pp"]
    lo, hi = d["ensemble_mean_deviation_pp"]["lowest"], d["ensemble_mean_deviation_pp"]["highest"]
    assert lo["value"] <= d["mean_deviation_pp"] <= hi["value"]
    assert d["missing_methods"] == []
    assert set(r["sources"]["timestamps"]) <= field_keys(unit)
    assert all(t >= load_field.TEST_FROM for t in r["sources"]["timestamps"])


def test_spread_by_hand():
    """One record checked by hand: spread = max - min over the 8 ensemble predictions."""
    row = data.deviations().filter(pl.col("unit") == "A").row(0, named=True)
    preds = [row[m] for m in data.ENSEMBLE]
    assert row["spread_pp"] == pytest.approx((max(preds) - min(preds)) * 100.0)
    assert row["deviation_pp"] == pytest.approx((row["baseline"] - row["measured_eff"]) * 100.0)


def test_demo_cases():
    """The numbers behind the demo: A runs better than expected, B's methods disagree."""
    a = tools.unit_summary("A")["data"]["ensemble_mean_deviation_pp"]
    assert a["highest"]["value"] < 0                       # every method: A above expectation
    b = tools.unit_summary("B")["data"]["ensemble_mean_deviation_pp"]
    assert b["lowest"]["value"] < 0 < b["highest"]["value"]  # methods disagree on the sign


def test_d_refusal_says_what_the_data_shows():
    msg = tools.unit_summary("D")["error"]["message"]
    d = tools.list_units()["data"]["units"]["D"]
    assert d["last_steady"] in msg
    assert f"{d['unsteady_test']} test-period records" in msg and "F6" in msg
    assert d["test_records"] == d["unsteady_test"] > 0


@pytest.mark.parametrize("fn", [tools.get_deviations, tools.compare_methods])
def test_new_tools_refuse_d_and_bad_units(fn):
    assert fn("D")["error"]["code"] == "no_test_records"
    assert fn("Z")["error"]["code"] == "unknown_unit"


# ------------------------------------------------------------ get_deviations
def test_get_deviations_after_test_data_ends():
    r = tools.get_deviations("B", start="2020-12-01")
    check_shape(r)
    assert r["error"]["code"] == "not_in_test_period"
    assert "2020-11-20" in r["error"]["message"]


def test_get_deviations_before_test_period():
    r = tools.get_deviations("A", end="2020-06-30")
    assert r["error"]["code"] == "not_in_test_period"


@pytest.mark.parametrize("unit", ["A", "B", "C", "E"])
@pytest.mark.parametrize("bucket", ["week", "month"])
def test_buckets_add_up(unit, bucket):
    r = tools.get_deviations(unit, bucket=bucket)
    check_shape(r)
    if r["data"]["truncated"]:                        # weekly buckets of a long period
        assert len(r["data"]["rows"]) == tools.MAX_ROWS
    else:
        assert sum(row["n"] for row in r["data"]["rows"]) == tools.unit_summary(unit)["data"]["n_test"]


def test_row_cap():
    r = tools.get_deviations("B")
    d = r["data"]
    assert d["total_rows"] == 174 and d["truncated"] and len(d["rows"]) == tools.MAX_ROWS
    assert "bucket" in d["hint"]
    assert len(r["sources"]["timestamps"]) == tools.MAX_ROWS


def test_date_range_is_inclusive():
    rows = tools.get_deviations("B", start="2020-10-02", end="2020-10-02")["data"]["rows"]
    assert rows and all(row["timestamp"].startswith("2020-10-02") for row in rows)


@pytest.mark.parametrize("kwargs, code", [
    ({"start": "July"}, "bad_date"),
    ({"end": "2020-13-01"}, "bad_date"),
    ({"start": "2020-11-01", "end": "2020-10-01"}, "bad_date"),
    ({"bucket": "day"}, "bad_argument"),
])
def test_get_deviations_bad_arguments(kwargs, code):
    r = tools.get_deviations("A", **kwargs)
    check_shape(r)
    assert r["error"]["code"] == code


# ---------------------------------------------------------------- get_record
def test_get_record_widest_spread():
    """The record unit_summary names as the widest spread, fetched directly."""
    s = tools.unit_summary("B")["data"]
    r = tools.get_record("B", s["max_spread_at"])
    check_shape(r)
    rec = r["data"]["records"][0]
    assert rec["expected"]["spread_pp"] == s["max_spread_pp"]
    assert set(rec["expected"]["predictions_eff"]) == set(data.ENSEMBLE)
    assert rec["hnn"] != 0.0                         # small values keep their digits


def test_get_record_date_only_returns_the_day():
    recs = tools.get_record("B", "2020-10-02")["data"]["records"]
    assert recs and all(r["timestamp"].startswith("2020-10-02") for r in recs)


def test_get_record_unsteady_test_record():
    d = tools.list_units()["data"]["units"]["D"]
    r = tools.get_record("D", d["first_unsteady_test"])
    rec = r["data"]["records"][0]
    assert rec["expected"] is None and "F6" in rec["no_expected_reason"]
    assert "F6" in r["sources"]["rules"]


def test_get_record_train_record():
    ts = data.field().filter(pl.col("unit") == "A", pl.col("split") == "train", pl.col("steady"))["timestamp"][0]
    rec = tools.get_record("A", ts)["data"]["records"][0]
    assert rec["expected"] is None and "F7" in rec["no_expected_reason"]


def test_get_record_not_found_suggests_nearest():
    r = tools.get_record("A", "2019-03-01")
    check_shape(r)
    assert r["error"]["code"] == "record_not_found"
    nearest = re.findall(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", r["error"]["message"])
    assert len(nearest) == 3 and set(nearest) <= field_keys("A")


def test_get_record_bad_input():
    assert tools.get_record("A", "yesterday")["error"]["code"] == "bad_date"
    assert tools.get_record("Q", "2020-10-02")["error"]["code"] == "unknown_unit"


# ----------------------------------------------------------- compare_methods
@pytest.mark.parametrize("unit", ["A", "B", "C", "E"])
def test_compare_methods_matches_field_scores(unit):
    r = tools.compare_methods(unit)
    check_shape(r)
    d = r["data"]
    expected = {s["method"]: s for s in SCORES["scores"]
                if s["unit"] == unit and s["target"] == "eff"}
    assert [m["method"] for m in d["methods"]] != []
    assert {m["method"] for m in d["methods"]} == set(data.ENSEMBLE)
    for m in d["methods"]:
        assert m["mae_pp"] == pytest.approx(expected[m["method"]]["mae"], abs=1e-3)
        assert m["mean_deviation_pp"] == pytest.approx(expected[m["method"]]["bias"], abs=1e-3)
        assert m["failed"] == 0
    maes = [m["mae_pp"] for m in d["methods"]]
    assert maes == sorted(maes) and d["best"] == d["methods"][0]["method"]
    assert d["methods"][d["reference_rank"] - 1]["method"] == "baseline"


# --------------------------------------------------------------- explain_rule
@pytest.mark.parametrize("rule", tools.RULE_IDS)
def test_explain_rule_text_from_docstring(rule):
    r = tools.explain_rule(rule.lower())
    check_shape(r)
    assert r["ok"] and r["data"]["rule"] == rule
    assert r["data"]["text"] and r["data"]["text"] in " ".join(load_field.__doc__.split())
    assert r["data"]["records_kept"] == STATS["records"]


def test_explain_rule_counts():
    assert tools.explain_rule("F2")["data"]["counts"] == {"F2_missing_a_value": STATS["F2_missing_a_value"]}
    f6 = tools.explain_rule("F6")["data"]["counts"]
    assert f6["flagged_unsteady"] == STATS["records"] - STATS["steady"]
    assert "30 June 2020" in tools.explain_rule("F7")["data"]["text"]


def test_explain_rule_unknown():
    r = tools.explain_rule("F9")
    check_shape(r)
    assert r["error"]["code"] == "unknown_rule"


# -------------------------------------------------------------- missing input
def test_missing_predictions_file(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "PREDICTIONS_FILE", tmp_path / "predictions.parquet")
    for r in (tools.list_units(), tools.unit_summary("A")):
        check_shape(r)
        assert r["error"]["code"] == "missing_input"
        assert "model.py" in r["error"]["message"]
