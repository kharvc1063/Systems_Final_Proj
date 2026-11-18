"""Tests for copilot/policy.py and the assess_unit tool. No LLM involved.

    uv run --with pytest python -m pytest tests/ -v

The first half checks the rules on hand-made rows, the second half checks the verdicts on the
real data that the demo relies on.
"""
import json

import polars as pl
import pytest

from copilot import data, policy, tools

RANGES = {"speed_rpm": (9000.0, 11000.0), "flow_acfm": (1000.0, 3000.0), "head_ft_lbf_lbm": (20000.0, 30000.0)}
INSIDE = {"speed_rpm": 10000.0, "flow_acfm": 2000.0, "head_ft_lbf_lbm": 25000.0}
METHODS = ["m1", "m2", "m3"]


def rows(deviations_pp: list[float], n: int = policy.MIN_RECORDS, outside: int = 0) -> pl.DataFrame:
    """n identical records, measured 0.80, method i predicting 0.80 + deviations_pp[i] / 100.
    The first `outside` records have a head below the training range."""
    out = []
    for k in range(n):
        r = {"measured_eff": 0.80, **INSIDE}
        if k < outside:
            r["head_ft_lbf_lbm"] = 15000.0
        r |= {m: 0.80 + d / 100.0 for m, d in zip(METHODS, deviations_pp)}
        out.append(r)
    return pl.DataFrame(out)


# ------------------------------------------------------------ rules, by hand
@pytest.mark.parametrize("devs, verdict", [
    ([2.0, 3.0, 4.0], "below_expected"),
    ([-2.0, -3.0, -1.5], "above_expected"),
    ([0.2, 0.5, 0.9], "within_band"),
    ([-0.2, -0.4, -0.1], "within_band"),
    ([-0.5, 3.0, 4.0], "inconclusive"),        # one method disagrees on the sign
    ([0.0, 3.0, 4.0], "inconclusive"),         # zero is not a sign
])
def test_verdict_rules(devs, verdict):
    assert policy.window_verdict(rows(devs), METHODS, RANGES)["verdict"] == verdict


def test_band_edge_counts_as_a_change():
    v = policy.window_verdict(rows([0.5, 1.0, 2.0]), METHODS, RANGES)      # median exactly 1.0 pp
    assert v["verdict"] == "below_expected"


def test_too_few_records():
    v = policy.window_verdict(rows([2.0, 3.0, 4.0], n=policy.MIN_RECORDS - 1), METHODS, RANGES)
    assert v["verdict"] == "too_few_records" and "median_deviation_pp" not in v["evidence"]


def test_unconfirmed_only_above_the_share():
    n = 10
    at = policy.window_verdict(rows([2, 3, 4], n=n, outside=5), METHODS, RANGES)       # exactly 0.5
    above = policy.window_verdict(rows([2, 3, 4], n=n, outside=6), METHODS, RANGES)
    assert (at["verdict"], at["unconfirmed"]) == ("below_expected", False)
    assert (above["verdict"], above["unconfirmed"]) == ("below_expected", True)    # direction kept
    assert above["evidence"]["n_outside_training_range"] == 6


@pytest.mark.parametrize("measured, position", [(0.70, "below_range"), (0.75, "inside_range"),
                                                (0.80, "inside_range"), (0.85, "above_range")])
def test_record_position(measured, position):
    assert policy.record_position(measured, 0.75, 0.80) == position


def test_outside_inputs():
    assert policy.outside_inputs(INSIDE, RANGES) == []
    assert policy.outside_inputs({**INSIDE, "head_ft_lbf_lbm": 35000.0}, RANGES) == ["head_ft_lbf_lbm"]


def test_inputs_follow_model_py():
    import model
    assert list(policy.MODEL_INPUTS) == model.TARGETS["eff"][0]


# ------------------------------------------------------- verdicts, real data
def verdict(unit, **kwargs):
    r = tools.assess_unit(unit, **kwargs)
    json.dumps(r)
    return r["data"]["verdict"], r["data"]["unconfirmed"]


@pytest.mark.parametrize("unit, kwargs, expected", [
    ("A", {}, ("above_expected", False)),                  # every method: A runs better than expected
    ("B", {}, ("inconclusive", True)),
    ("C", {}, ("within_band", False)),                     # all positive, but median 0.51 pp
    ("E", {}, ("inconclusive", True)),
    ("B", {"start": "2020-10-01", "end": "2020-11-30"}, ("below_expected", True)),   # extrapolated
])
def test_demo_verdicts(unit, kwargs, expected):
    assert verdict(unit, **kwargs) == expected


def test_d_is_refused():
    assert tools.assess_unit("D")["error"]["code"] == "no_test_records"


def monthly(unit):
    return {w["period"][:7]: (w["verdict"], w["unconfirmed"])
            for w in tools.assess_unit(unit, bucket="month")["data"]["windows"]}


def test_monthly_verdicts():
    b = monthly("B")
    assert b["2020-07"][0] == b["2020-08"][0] == "inconclusive"
    assert b["2020-09"][0] == "too_few_records"                       # n = 3
    assert b["2020-10"] == b["2020-11"] == ("below_expected", True)
    a = monthly("A")
    assert a["2020-07"] == a["2020-08"] == ("above_expected", False)
    assert a["2020-12"][0] == "too_few_records"                       # n = 8


def test_b_october_context_shows_the_head_shift():
    """Cause check C1: the operating point the models never saw."""
    c = tools.assess_unit("B", start="2020-10-01", end="2020-11-30")["data"]["context"]
    head = c["variables"]["head_ft_lbf_lbm"]
    assert head["window_mean"] < head["training_min"]
    assert head["n_outside_training_range"] == 68
    assert c["n_steady"] == 94
    assert c["unsteady_share"]["window"] < c["unsteady_share"]["training"]    # C4: fewer F6 flags


def test_monthly_context_is_small():
    w = tools.assess_unit("B", bucket="month")["data"]["windows"][0]
    assert set(w["context"]) == {"window_mean", "unsteady_share"}


def test_assess_bad_arguments():
    assert tools.assess_unit("B", start="2020-12-01")["error"]["code"] == "not_in_test_period"
    assert tools.assess_unit("B", bucket="year")["error"]["code"] == "bad_argument"


# ------------------------------------------------------ get_record additions
def test_get_record_position_and_extrapolation():
    rec = tools.get_record("B", "2020-10-02")["data"]["records"][0]
    assert rec["expected"]["position"] == "inside_range"       # 0.787 inside [0.654, 0.813]
    assert rec["outside_training_range"] == ["head_ft_lbf_lbm"]


def test_get_record_position_above_range():
    """A runs better than every method expects on most records."""
    d = data.deviations().filter(pl.col("unit") == "A", pl.col("measured_eff") > pl.col("ensemble_max_eff"))
    rec = tools.get_record("A", d["timestamp"][0])["data"]["records"][0]
    assert rec["expected"]["position"] == "above_range"


def test_train_record_is_inside_training_range():
    ts = data.field().filter(pl.col("unit") == "A", pl.col("split") == "train", pl.col("steady"))["timestamp"][0]
    assert tools.get_record("A", ts)["data"]["records"][0]["outside_training_range"] == []
