"""Tests for copilot/whatif.py and the what-if tools (predict_efficiency, find_flow_for_efficiency).
Against the real processed data. No LLM involved.

    uv run --with pytest python -m pytest tests/ -v
"""
import json

import numpy as np
import polars as pl
import pytest

import model
from copilot import data, guard, policy, registry, tools, whatif


def check_shape(result: dict):
    json.dumps(result)
    assert set(result["sources"]) == {"files", "rules", "timestamps"}
    assert ("data" in result) if result["ok"] else (set(result["error"]) == {"code", "message"})


# ---------------------------------------------------------------- the refit is the benchmark fit
@pytest.mark.parametrize("unit", ["A", "B", "C", "E"])
def test_refit_reproduces_frozen_predictions(unit):
    """The what-if models are the models behind every verdict: same predictions on the test records."""
    fit = whatif.fitted(unit)
    test = fit.records.filter(pl.col("split") == "test")
    X, _ = model.arrays(test, "eff")
    pred = fit.predict(X)
    frozen = data.deviations().filter(pl.col("unit") == unit).sort("timestamp")
    assert frozen["timestamp"].to_list() == test["timestamp"].to_list()
    for m in data.ENSEMBLE:
        np.testing.assert_allclose(pred[m], frozen[m].to_numpy(), rtol=0, atol=1e-9, err_msg=m)


def test_fit_is_cached():
    assert whatif.fitted("A") is whatif.fitted("A")


def test_support_threshold_is_a_training_distance():
    fit = whatif.fitted("A")
    assert fit.supported(fit.X).mean() >= policy.SUPPORT_QUANTILE      # by construction
    assert 0 < fit.threshold < 2


def test_default_head_is_smooth_along_flow():
    """A step in the assumed head makes false crossings; the weighted average has none."""
    fit = whatif.fitted("A")
    heads = np.array([fit.default_head(10500, f) for f in np.linspace(2400, 2900, 101)])
    assert np.abs(np.diff(heads)).max() < 50                            # ft-lbf/lbm per 5 acfm


# ---------------------------------------------------------------- predict_efficiency
def test_predict_inside_range():
    r = tools.predict_efficiency("A", 10500, 2500)
    check_shape(r)
    d = r["data"]
    assert set(d["predictions_eff"]) == set(data.ENSEMBLE)
    assert d["lowest_eff"] <= d["median_eff"] <= d["highest_eff"]
    assert d["spread_pp"] == pytest.approx((d["highest_eff"] - d["lowest_eff"]) * 100, abs=0.01)
    assert d["head_source"] != "given" and "training period" in d["basis"]
    assert d["nearest_training_record"]["timestamp"] in r["sources"]["timestamps"]


def test_predict_with_head_given_matches_the_model():
    fit = whatif.fitted("C")
    row = fit.X[10]
    r = tools.predict_efficiency("C", *row)
    assert r["data"]["head_source"] == "given"
    direct = fit.predict(row)
    assert r["data"]["reference_eff"] == tools._round(direct["baseline"][0])


@pytest.mark.parametrize("args, code", [
    (("A", 5000, 2500), "outside_training_range"),             # the bug2 speed
    (("A", 10500, 9000), "outside_training_range"),
    (("A", 10500, 2500, 1.0), "outside_training_range"),       # head far below the range
    (("A", 9500, 3100), "no_nearby_training_data"),            # inside every range, never ran there
    (("Z", 10500, 2500), "unknown_unit"),
    (("A", "fast", 2500), "bad_argument"),
])
def test_predict_refusals(args, code):
    r = tools.predict_efficiency(*args)
    check_shape(r)
    assert r["error"]["code"] == code


def test_outside_message_gives_the_range():
    msg = tools.predict_efficiency("A", 5000, 2500)["error"]["message"]
    lo = whatif.fitted("A").X[:, 0].min()
    assert str(tools._round(lo)) in msg and "2020-07-01" in msg


def test_unit_D_has_what_if_but_no_verdict():
    assert tools.assess_unit("D")["error"]["code"] == "no_test_records"
    assert tools.predict_efficiency("D", 11000, 2900)["ok"]


# ---------------------------------------------------------------- find_flow_for_efficiency
def test_find_flow_one_pp_lower():
    r = tools.find_flow_for_efficiency("A", 10500, change=-1, change_unit="pp")
    check_shape(r)
    d = r["data"]
    assert d["target_eff"] == pytest.approx(d["start_eff"] - 0.01, abs=1e-4)
    assert d["crossings"]
    for c in d["crossings"]:
        assert c["median_eff"] == pytest.approx(d["target_eff"], abs=5e-4)
        assert c["methods_reaching_target"] >= 1
        lo, hi = c["flow_range_across_methods"]["min"], c["flow_range_across_methods"]["max"]
        assert lo <= hi
        assert any(r_["min"] <= c["flow_acfm"] <= r_["max"] for r_ in d["reachable"]["usable_flow_ranges"])


def test_relative_change_and_absolute_target_agree():
    rel = tools.find_flow_for_efficiency("A", 10500, change=-1, change_unit="percent")["data"]
    target = rel["target_eff"] * 100
    ab = tools.find_flow_for_efficiency("A", 10500, target_eff_pct=target)["data"]
    assert rel["target_eff"] == pytest.approx(rel["start_eff"] * 0.99, abs=1e-4)
    # the target is rounded to 4 figures in the result and the curve is flat, so compare efficiencies
    assert ab["target_eff"] == pytest.approx(rel["target_eff"], abs=1e-4)
    assert ab["crossings"][0]["median_eff"] == pytest.approx(rel["crossings"][0]["median_eff"], abs=5e-4)


def test_twenty_percent_is_not_reachable():
    r = tools.find_flow_for_efficiency("A", 10500, change=-20, change_unit="percent")
    assert r["error"]["code"] == "target_not_reachable"
    assert "extrapolating" in r["error"]["message"]


@pytest.mark.parametrize("kwargs, code", [
    ({"speed_rpm": 5000, "change": -20, "change_unit": "percent"}, "outside_training_range"),
    ({"speed_rpm": 10500}, "bad_argument"),                                       # no target
    ({"speed_rpm": 10500, "change": -1, "target_eff_pct": 77}, "bad_argument"),   # both
    ({"speed_rpm": 10500, "change": -1}, "bad_argument"),                         # no change_unit
    ({"speed_rpm": 10500, "change": -1, "change_unit": "pp", "from_flow_acfm": 9000}, "outside_training_range"),
])
def test_find_flow_refusals(kwargs, code):
    r = tools.find_flow_for_efficiency("A", **kwargs)
    check_shape(r)
    assert r["error"]["code"] == code


def test_crossings_merge_wiggles():
    flows = np.linspace(0, 10, 11)
    curve = np.array([5, 4, 3.01, 2.99, 3.01, 2.99, 2, 1, 0, -1, -2], dtype=float)
    assert len(tools._crossings(flows, curve, np.ones(11, bool), 3.0)) == 1
    assert tools._crossings(flows, curve, np.zeros(11, bool), 3.0) == []


# ---------------------------------------------------------------- what the LLM can quote
def test_answer_numbers_pass_the_guard():
    r = tools.find_flow_for_efficiency("A", 10500, change=-1, change_unit="pp")
    c = r["data"]["crossings"][0]
    text = (f"Unit A at 10500 rpm reaches {r['data']['target_eff'] * 100:.2f}% at about "
            f"{c['flow_acfm']:.2f} acfm (methods: {c['flow_range_across_methods']['min']:.2f} to "
            f"{c['flow_range_across_methods']['max']:.2f} acfm).")
    assert guard.check_answer(text, [r], "what flow gives 1 pp less at 10500 rpm?")["ok"]


def test_registered_with_number_types():
    assert registry.call("predict_efficiency", {"unit": "A", "speed_rpm": 10500, "flow_acfm": 2500}) == \
        tools.predict_efficiency("A", 10500, 2500)
    decl = {d["name"]: d for d in registry.declarations()}
    assert decl["find_flow_for_efficiency"]["parameters"]["required"] == ["unit", "speed_rpm"]
