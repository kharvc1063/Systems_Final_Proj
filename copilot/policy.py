"""Policies: the rules that turn deviation numbers into a verdict. Code decides, the LLM only words it.

Window verdict, checked in this order:
  too_few_records   fewer than MIN_RECORDS test records in the window
  inconclusive      the ensemble methods' mean deviations do not all have the same sign
  within_band       same sign, but the median of the methods' mean deviations is under BAND_PP
  below_expected    all positive and median >= BAND_PP: running below its training-period expectation
  above_expected    all negative and median <= -BAND_PP: running better than expected
A unit with no test records at all is refused by the tools (no_test_records) before this point.

unconfirmed: more than EXTRAP_SHARE of the window's records have a model input (speed, flow or
head) outside the unit's training range. The models extrapolate there, and the benchmark shows
every method's error grows when it does, so the verdict keeps its direction but is marked
unconfirmed.

In-range check: when a window's verdict is unconfirmed, the same rule (same thresholds) is run on
only the records whose inputs are all inside the training range (in_range_verdict). Where the models
interpolate, their verdict can be trusted; the result describes the unit at its usual operating
conditions, not at the new ones, and that limit is stated with it.

Record position: the measured efficiency below, inside or above the ensemble range.

Assumptions, stated in the README:
  BAND_PP = 1.0 pp is a judgment call, not a published field-efficiency uncertainty.
  The training range is each input's own min and max, so a combination of inputs that never
  occurred together in training is not caught.
"""
import statistics

import polars as pl

import model

MIN_RECORDS = 10
BAND_PP = 1.0
EXTRAP_SHARE = 0.5

MODEL_INPUTS = tuple(model.TARGETS["eff"][0])          # speed_rpm, flow_acfm, head_ft_lbf_lbm
# what the cause checks C1 to C3 compare against the training period
CONTEXT = MODEL_INPUTS + ("pressure_ratio", "molar_mass", "k_ideal", "z_suction",
                          "ts_c", "td_c", "ps_kpa", "pd_kpa")

THRESHOLDS = {"min_records": MIN_RECORDS, "band_pp": BAND_PP, "extrapolated_share": EXTRAP_SHARE}


def training_ranges(train: pl.DataFrame) -> dict[str, tuple[float, float]]:
    """(min, max) of each model input over the unit's steady training records."""
    return {c: (train[c].min(), train[c].max()) for c in MODEL_INPUTS}


def outside_expr(ranges: dict[str, tuple[float, float]]) -> pl.Expr:
    """True for a row with any model input outside its training range."""
    cond = pl.lit(False)
    for c, (lo, hi) in ranges.items():
        cond = cond | (pl.col(c) < lo) | (pl.col(c) > hi)
    return cond


def outside_inputs(row: dict, ranges: dict[str, tuple[float, float]]) -> list[str]:
    """The model inputs of one record that lie outside the training range."""
    return [c for c, (lo, hi) in ranges.items() if not lo <= row[c] <= hi]


def record_position(measured: float, low: float, high: float) -> str:
    """Measured efficiency against the ensemble range. below_range: lower than every method expects."""
    if measured < low:
        return "below_range"
    if measured > high:
        return "above_range"
    return "inside_range"


def window_verdict(rows: pl.DataFrame, members: list[str], ranges: dict) -> dict:
    """Verdict and its evidence for one window of deviation rows. rows needs measured_eff,
    one column per ensemble method, and the model inputs."""
    n = rows.height
    n_outside = rows.filter(outside_expr(ranges)).height if n else 0
    share = n_outside / n if n else 0.0
    evidence = {"n": n, "n_outside_training_range": n_outside,
                "outside_training_range_share": share}
    if n < MIN_RECORDS:
        return {"verdict": "too_few_records", "unconfirmed": False, "evidence": evidence}

    per_method = {m: ((rows[m] - rows["measured_eff"]) * 100.0).mean() for m in members}
    values = list(per_method.values())
    median = statistics.median(values)
    same_sign = all(v > 0 for v in values) or all(v < 0 for v in values)
    evidence |= {"method_mean_deviation_pp": per_method, "median_deviation_pp": median,
                 "lowest_pp": min(values), "highest_pp": max(values), "same_sign": same_sign}
    if not same_sign:
        verdict = "inconclusive"
    elif abs(median) < BAND_PP:
        verdict = "within_band"
    else:
        verdict = "below_expected" if median > 0 else "above_expected"
    return {"verdict": verdict, "unconfirmed": share > EXTRAP_SHARE, "evidence": evidence}


def in_range_verdict(rows: pl.DataFrame, members: list[str], ranges: dict) -> dict:
    """window_verdict on the records whose model inputs are all inside the training range.
    Used only when the whole window is unconfirmed (see the module docstring)."""
    inside = rows.filter(~outside_expr(ranges))
    v = window_verdict(inside, members, ranges)
    ev = v["evidence"]
    out = {"verdict": v["verdict"], "n": inside.height, "n_window": rows.height}
    for key in ("median_deviation_pp", "lowest_pp", "highest_pp", "same_sign"):
        if key in ev:
            out[key] = ev[key]
    return out


def operating_context(window: pl.DataFrame, train: pl.DataFrame, train_all: pl.DataFrame,
                      window_all: pl.DataFrame) -> dict:
    """Cause checks C1 to C4: the window's operating point and gas against the training period.
    window/train are steady records; *_all include the unsteady ones (for C4, rule F6)."""
    out = {}
    for c in CONTEXT:
        lo, hi = train[c].min(), train[c].max()
        out[c] = {"window_mean": window[c].mean(), "training_mean": train[c].mean(),
                  "training_min": lo, "training_max": hi,
                  "n_outside_training_range": window.filter((pl.col(c) < lo) | (pl.col(c) > hi)).height}
    unsteady = {"window": 1 - window_all["steady"].mean() if window_all.height else None,
                "training": 1 - train_all["steady"].mean()}
    return {"variables": out, "unsteady_share": unsteady, "n_steady": window.height}
