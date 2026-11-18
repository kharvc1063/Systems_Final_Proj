"""The copilot's tools: plain functions that fetch numbers, testable without the LLM.

Every tool returns the same shape, so the LLM can cite and the UI can show sources:

    {"ok": True,  "data": {...}, "sources": {"files": [...], "rules": [...], "timestamps": [...]}}
    {"ok": False, "error": {"code": "...", "message": "..."}, "sources": {...}}

Error codes: unknown_unit, unknown_rule, no_test_records, not_in_test_period,
record_not_found, bad_date, bad_argument, missing_input, and unknown_tool (registry.call).
What-if tools (8, 9) add: outside_training_range, no_nearby_training_data, target_not_reachable,
too_few_records.
Efficiency in fractions (_eff), deviation and spread in percentage points (_pp).
Tools return numbers only. Words such as "degraded" belong to the policies (Phase 3).
"""
import functools
import re
from datetime import datetime

import numpy as np
import polars as pl

import common
import field_scores
import load_field
from copilot import data, policy, whatif

RULE_IDS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
DIGITS = 3
MAX_ROWS = 50                                  # keeps a tool result small enough for the LLM
BUCKETS = {"week": "1w", "month": "1mo"}       # polars truncate intervals
TS_FORMAT = "%Y-%m-%d %H:%M:%S"                # field.parquet timestamps, plant time


# ---------------------------------------------------------------------------
# output format
# ---------------------------------------------------------------------------
def _rel(path) -> str:
    return path.relative_to(common.ROOT).as_posix()


def _sources(files=(), rules=(), timestamps=()) -> dict:
    return {"files": [_rel(f) for f in files], "rules": list(rules), "timestamps": list(timestamps)}


def ok(payload: dict, files=(), rules=(), timestamps=()) -> dict:
    return {"ok": True, "data": payload, "sources": _sources(files, rules, timestamps)}


def fail(code: str, message: str, files=(), rules=()) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}, "sources": _sources(files, rules)}


def _round(x):
    """3 decimals, or 4 significant figures below 1, so head / speed^2 (about 2e-4) is not 0.0."""
    if x is None:
        return None
    x = float(x)
    return round(x, DIGITS) if abs(x) >= 1 else float(f"{x:.4g}")


def tool(fn):
    """Wraps a tool so a missing input file comes back as an error result, not an exception.
    Like wrapping a C function to turn a failed fopen into a return code."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except data.MissingInput as e:
            return fail("missing_input", str(e))
    return wrapper


def _unit(unit) -> str | None:
    """'b', ' B ' -> 'B'. None if it is not one of the five units."""
    u = str(unit).strip().upper()
    return u if u in data.UNITS else None


def _unknown_unit(unit) -> dict:
    return fail("unknown_unit", f"unit {unit!r} does not exist. Units are {', '.join(data.UNITS)}.")


def _parse_time(text) -> tuple[str, bool] | None:
    """'2020-10-02' -> ('2020-10-02', True), '2020-10-02 12:00' -> ('2020-10-02 12:00:00', False).
    The bool says the text was a date only. None if it is not a date."""
    s = str(text).strip()
    for fmt, date_only in (("%Y-%m-%d", True), ("%Y-%m-%d %H:%M", False), (TS_FORMAT, False)):
        try:
            t = datetime.strptime(s, fmt)
        except ValueError:
            continue
        return (t.strftime("%Y-%m-%d"), True) if date_only else (t.strftime(TS_FORMAT), False)
    return None


def _bad_date(text) -> dict:
    return fail("bad_date", f"{text!r} is not a date. Use YYYY-MM-DD or YYYY-MM-DD HH:MM.")


def _with_time(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(time=pl.col("timestamp").str.to_datetime(TS_FORMAT))


# ---------------------------------------------------------------------------
# 1. list_units
# ---------------------------------------------------------------------------
def _unit_counts() -> dict[str, dict]:
    f = data.field()
    test, steady = pl.col("split") == "test", pl.col("steady")
    counts = f.group_by("unit").agg(
        records=pl.len(),
        steady=steady.sum(),
        steady_train=(steady & (pl.col("split") == "train")).sum(),
        steady_test=(steady & test).sum(),
        test_records=test.sum(),
        unsteady_test=(~steady & test).sum(),
        last_steady=pl.col("timestamp").filter(steady).max(),
        first_unsteady_test=pl.col("timestamp").filter(~steady & test).min(),
        last_unsteady_test=pl.col("timestamp").filter(~steady & test).max(),
    )
    predicted = set(data.deviations()["unit"].unique().to_list())
    out = {}
    for row in counts.sort("unit").iter_rows(named=True):
        has = row["unit"] in predicted
        out[row["unit"]] = {**row, "has_predictions": has,
                            "reason": None if has else field_scores.why_missing(row)}
        del out[row["unit"]]["unit"]
    return out


def _no_test_records(u: str) -> dict:
    """The refusal for a unit with no expected-efficiency values, with what the data does show."""
    files = (data.PREDICTIONS_FILE, data.FIELD_FILE)
    c = _unit_counts()[u]
    msg = f"unit {u} has no expected-efficiency values: {c['reason']}."
    if c["last_steady"]:
        msg += f" Its last steady record is {c['last_steady']}."
    if c["unsteady_test"]:
        msg += (f" Its {c['unsteady_test']} test-period records ({c['first_unsteady_test']} to "
                f"{c['last_unsteady_test']}) were flagged unsteady by F6.")
    return fail("no_test_records", msg, files=files, rules=("F6", "F7"))


def _unit_rows(unit) -> tuple[str | None, pl.DataFrame | None, dict | None]:
    """(unit, its deviation rows, None), or (None, None, error result)."""
    u = _unit(unit)
    if u is None:
        return None, None, _unknown_unit(unit)
    rows = data.deviations().filter(pl.col("unit") == u)
    if rows.height == 0:
        return None, None, _no_test_records(u)
    return u, rows, None


@tool
def list_units() -> dict:
    """Every field unit with its record counts and whether it has expected-efficiency values."""
    return ok({"units": _unit_counts(), "test_period_from": load_field.TEST_FROM},
              files=(data.FIELD_FILE, data.PREDICTIONS_FILE), rules=("F6", "F7"))


# ---------------------------------------------------------------------------
# 2. unit_summary
# ---------------------------------------------------------------------------
@tool
def unit_summary(unit: str) -> dict:
    """Test-period summary of one unit: reference-model deviation, its error, and the ensemble spread."""
    u, rows, error = _unit_rows(unit)
    if error:
        return error
    files = (data.PREDICTIONS_FILE, data.FIELD_FILE)

    members = [m for m in data.ENSEMBLE if m in rows.columns]
    # mean deviation of each ensemble method over the same records
    per_method = {m: ((rows[m] - rows["measured_eff"]) * 100.0).mean() for m in members}
    low = min(per_method, key=per_method.get)
    high = max(per_method, key=per_method.get)
    widest = rows.sort("spread_pp", descending=True).row(0, named=True)
    first, last = rows["timestamp"].min(), rows["timestamp"].max()

    return ok({
        "unit": u,
        "n_test": rows.height,
        "first": first,
        "last": last,
        "mean_measured_eff": _round(rows["measured_eff"].mean()),
        "mean_expected_eff": _round(rows["expected_eff"].mean()),
        "mean_deviation_pp": _round(rows["deviation_pp"].mean()),
        "reference_mae_pp": _round(rows["deviation_pp"].abs().mean()),
        "mean_spread_pp": _round(rows["spread_pp"].mean()),
        "max_spread_pp": _round(widest["spread_pp"]),
        "max_spread_at": widest["timestamp"],
        "ensemble_mean_deviation_pp": {"lowest": {"method": low, "value": _round(per_method[low])},
                                       "highest": {"method": high, "value": _round(per_method[high])}},
        "ensemble": members,
        "missing_methods": data.missing_methods(),
    }, files=files, rules=("F6", "F7"), timestamps=(first, last, widest["timestamp"]))


# ---------------------------------------------------------------------------
# 3. get_deviations
# ---------------------------------------------------------------------------
ROW_COLUMNS = ("measured_eff", "expected_eff", "deviation_pp", "ensemble_min_eff", "ensemble_max_eff",
               "spread_pp")


def _window(u: str, rows: pl.DataFrame, start, end, bucket) -> tuple[pl.DataFrame | None, dict | None]:
    """Checks the arguments and keeps the rows between start and end (whole days, inclusive).
    Returns (rows, None) or (None, error result)."""
    files = (data.PREDICTIONS_FILE, data.FIELD_FILE)
    if bucket is not None and bucket not in BUCKETS:
        return None, fail("bad_argument", f"bucket must be one of {', '.join(BUCKETS)}, or left out.")
    first, last = rows["timestamp"].min(), rows["timestamp"].max()
    lo = hi = None
    if start is not None:
        parsed = _parse_time(start)
        if parsed is None:
            return None, _bad_date(start)
        lo = parsed[0]                                   # a date sorts before its own times
    if end is not None:
        parsed = _parse_time(end)
        if parsed is None:
            return None, _bad_date(end)
        hi = parsed[0] + " 23:59:59" if parsed[1] else parsed[0]
    if lo and hi and lo > hi:
        return None, fail("bad_date", f"start {start} is after end {end}.")
    if (lo and lo > last) or (hi and hi < first):
        return None, fail(
            "not_in_test_period",
            f"unit {u} has expected-efficiency values from {first} to {last} only. "
            f"The test period starts {load_field.TEST_FROM} (F7) and covers steady records (F6).",
            files=files, rules=("F6", "F7"))
    if lo:
        rows = rows.filter(pl.col("timestamp") >= lo)
    if hi:
        rows = rows.filter(pl.col("timestamp") <= hi)
    if rows.height == 0:
        return None, fail("not_in_test_period",
                          f"unit {u} has no steady test records between {start} and {end}.",
                          files=files, rules=("F6", "F7"))
    return rows, None


@tool
def get_deviations(unit: str, start: str | None = None, end: str | None = None,
                   bucket: str | None = None) -> dict:
    """Deviation and spread per test record, or per week or month, between two optional dates."""
    u, rows, error = _unit_rows(unit)
    if error:
        return error
    files = (data.PREDICTIONS_FILE, data.FIELD_FILE)
    rows, error = _window(u, rows, start, end, bucket)
    if error:
        return error

    if bucket:
        out = (_with_time(rows)
               .group_by(period=pl.col("time").dt.truncate(BUCKETS[bucket]))
               .agg(n=pl.len(),
                    first=pl.col("timestamp").min(), last=pl.col("timestamp").max(),
                    mean_measured_eff=pl.col("measured_eff").mean(),
                    mean_expected_eff=pl.col("expected_eff").mean(),
                    mean_deviation_pp=pl.col("deviation_pp").mean(),
                    mean_spread_pp=pl.col("spread_pp").mean(),
                    max_spread_pp=pl.col("spread_pp").max())
               .sort("period")
               .with_columns(period=pl.col("period").dt.strftime("%Y-%m-%d")))
    else:
        out = rows.select("timestamp", *ROW_COLUMNS)

    total = out.height
    out = out.head(MAX_ROWS)
    records = [{k: (_round(v) if isinstance(v, float) else v) for k, v in r.items()}
               for r in out.iter_rows(named=True)]
    payload = {"unit": u, "bucket": bucket, "first": rows["timestamp"].min(), "last": rows["timestamp"].max(),
               "total_rows": total, "truncated": total > MAX_ROWS, "rows": records}
    if total > MAX_ROWS:
        payload["hint"] = (f"only the first {MAX_ROWS} of {total} rows are shown. "
                           "Ask for a shorter date range, or use bucket='week' or 'month'.")
    stamps = out["timestamp"].to_list() if not bucket else [payload["first"], payload["last"]]
    return ok(payload, files=files, rules=("F6", "F7"), timestamps=stamps)


# ---------------------------------------------------------------------------
# 4. get_record
# ---------------------------------------------------------------------------
def _nearest(u: str, text: str, n: int = 3) -> list[str]:
    """The n timestamps of unit u closest to the requested time."""
    target = datetime.strptime(text if len(text) > 10 else text + " 00:00:00", TS_FORMAT)
    f = _with_time(data.field().filter(pl.col("unit") == u))
    return (f.with_columns(gap=(pl.col("time") - pl.lit(target)).abs())
            .sort("gap").head(n).sort("timestamp")["timestamp"].to_list())


def _why_no_expected(record: dict) -> str:
    if record["split"] == "train":
        return (f"training period (before {load_field.TEST_FROM}, F7): the models were fit on these "
                "records, so there is no held-out expected value")
    return "flagged unsteady by F6: the models only predict steady records"


@tool
def get_record(unit: str, timestamp: str) -> dict:
    """One field record: the operating point and gas, plus its deviation and spread if it is a test record.
    A date without a time returns every record of that day (00:00 and 12:00)."""
    u = _unit(unit)
    if u is None:
        return _unknown_unit(unit)
    parsed = _parse_time(timestamp)
    if parsed is None:
        return _bad_date(timestamp)
    text, date_only = parsed
    files = (data.FIELD_FILE, data.PREDICTIONS_FILE)
    f = data.field().filter(pl.col("unit") == u)
    found = f.filter(pl.col("timestamp").str.starts_with(text) if date_only else pl.col("timestamp") == text)
    if found.height == 0:
        return fail("record_not_found",
                    f"unit {u} has no record at {text}. Nearest records: {', '.join(_nearest(u, text))}. "
                    "Records missing a value (F2) or failing screening (F3 to F5) were dropped by the loader.",
                    files=files, rules=("F2", "F3", "F4", "F5"))

    dev = data.deviations().filter(pl.col("unit") == u)
    members = [m for m in data.ENSEMBLE if m in dev.columns]
    ranges = policy.training_ranges(_training(u))
    records, rules = [], {"F1", "F4", "F7"}
    for rec in found.sort("timestamp").iter_rows(named=True):
        item = {k: (_round(v) if isinstance(v, float) else v) for k, v in rec.items()}
        item["outside_training_range"] = policy.outside_inputs(rec, ranges)
        hit = dev.filter(pl.col("timestamp") == rec["timestamp"])
        if hit.height:
            h = hit.row(0, named=True)
            item["expected"] = {**{c: _round(h[c]) for c in ROW_COLUMNS},
                                "position": policy.record_position(h["measured_eff"], h["ensemble_min_eff"],
                                                                   h["ensemble_max_eff"]),
                                "predictions_eff": {m: _round(h[m]) for m in members}}
            item["no_expected_reason"] = None
        else:
            item["expected"] = None
            item["no_expected_reason"] = _why_no_expected(rec)
        if not rec["steady"]:
            rules.add("F6")
        records.append(item)
    return ok({"unit": u, "records": records}, files=files, rules=sorted(rules),
              timestamps=[r["timestamp"] for r in records])


# ---------------------------------------------------------------------------
# 5. compare_methods
# ---------------------------------------------------------------------------
@tool
def compare_methods(unit: str) -> dict:
    """Error (MAE) and mean deviation of every ensemble method on one unit's test records, best first."""
    u, rows, error = _unit_rows(unit)
    if error:
        return error
    members = [m for m in data.ENSEMBLE if m in rows.columns]
    table = []
    for m in members:
        diff = (rows[m] - rows["measured_eff"]) * 100.0          # predicted minus measured, pp
        table.append({"method": m, "mae_pp": _round(diff.abs().mean()),
                      "mean_deviation_pp": _round(diff.mean()),
                      "n": rows.height - diff.null_count(), "failed": diff.null_count()})
    table.sort(key=lambda r: r["mae_pp"])
    ref_rank = next(i for i, r in enumerate(table, 1) if r["method"] == data.REFERENCE)
    return ok({"unit": u, "n_test": rows.height, "methods": table, "best": table[0]["method"],
               "reference": data.REFERENCE, "reference_rank": ref_rank,
               "missing_methods": data.missing_methods()},
              files=(data.PREDICTIONS_FILE,), rules=("F6", "F7"),
              timestamps=(rows["timestamp"].min(), rows["timestamp"].max()))


# ---------------------------------------------------------------------------
# 7. assess_unit
# ---------------------------------------------------------------------------
def _training(u: str, steady_only: bool = True) -> pl.DataFrame:
    """The unit's training-period records. Steady ones are what model.py fit on."""
    f = data.field().filter(pl.col("unit") == u, pl.col("split") == "train")
    return f.filter(pl.col("steady")) if steady_only else f


def _rounded(obj):
    """Rounds every float in a nested dict or list."""
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v) for v in obj]
    return _round(obj) if isinstance(obj, float) else obj


def _assess(rows: pl.DataFrame, members, ranges, train, train_all, u) -> dict:
    """Verdict plus operating context for one window of deviation rows."""
    f = data.field().filter(pl.col("unit") == u)
    first, last = rows["timestamp"].min(), rows["timestamp"].max()
    window_all = f.filter(pl.col("timestamp").is_between(pl.lit(first), pl.lit(last)))
    steady = f.join(rows.select("timestamp"), on="timestamp")
    out = policy.window_verdict(rows, members, ranges)
    out["first"], out["last"] = first, last
    out["context"] = policy.operating_context(steady, train, train_all, window_all)
    return out


@tool
def assess_unit(unit: str, start: str | None = None, end: str | None = None,
                bucket: str | None = None) -> dict:
    """Verdict on one unit's efficiency for the test period, a date range, or each week or month:
    below_expected, above_expected, within_band, inconclusive or too_few_records, marked unconfirmed
    when most records lie outside the training range. When unconfirmed, also returns in_range: the
    same verdict on only the records inside the training range, where the models can be trusted.
    Also returns the evidence (each method's mean deviation) and the operating point and gas against
    the training period, for checking causes."""
    u, rows, error = _unit_rows(unit)
    if error:
        return error
    rows, error = _window(u, rows, start, end, bucket)
    if error:
        return error
    files = (data.PREDICTIONS_FILE, data.FIELD_FILE)
    members = [m for m in data.ENSEMBLE if m in rows.columns]
    train, train_all = _training(u), _training(u, steady_only=False)
    ranges = policy.training_ranges(train)
    inputs = data.field().filter(pl.col("unit") == u).select("timestamp", *policy.MODEL_INPUTS)
    rows = rows.join(inputs, on="timestamp")

    payload = {"unit": u, "bucket": bucket, "thresholds": policy.THRESHOLDS,
               "training_range": {c: {"min": lo, "max": hi} for c, (lo, hi) in ranges.items()},
               "ensemble": members, "missing_methods": data.missing_methods()}
    if bucket:
        windows = []
        for (period,), g in (_with_time(rows)
                             .with_columns(period=pl.col("time").dt.truncate(BUCKETS[bucket]))
                             .partition_by("period", as_dict=True).items()):
            w = _assess(g, members, ranges, train, train_all, u)
            w["period"] = period.strftime("%Y-%m-%d")
            # per bucket, keep only the window means so the result stays small
            w["context"] = {"window_mean": {c: v["window_mean"] for c, v in w["context"]["variables"].items()},
                            "unsteady_share": w["context"]["unsteady_share"]["window"]}
            windows.append(w)
        windows.sort(key=lambda w: w["period"])
        payload["windows"] = windows[:MAX_ROWS]
        payload["training_unsteady_share"] = 1 - train_all["steady"].mean()
        stamps = [rows["timestamp"].min(), rows["timestamp"].max()]
    else:
        payload |= _assess(rows, members, ranges, train, train_all, u)
        if payload["unconfirmed"]:
            payload["in_range"] = policy.in_range_verdict(rows, members, ranges)
        stamps = [payload["first"], payload["last"]]
    return ok(_rounded(payload), files=files, rules=("F6", "F7"), timestamps=stamps)


# ---------------------------------------------------------------------------
# 8, 9. what-if: predict_efficiency, find_flow_for_efficiency
# ---------------------------------------------------------------------------
UNITS_OF = {"speed_rpm": "rpm", "flow_acfm": "acfm", "head_ft_lbf_lbm": "ft-lbf/lbm"}
HEAD_SOURCE = ("not given: a weighted average of the training heads near this speed and flow (head is "
               "only partly set by speed and flow, so giving the head makes the prediction more specific)")
CHANGE_UNITS = ("percent", "pp")


def _basis(u: str) -> str:
    return (f"the {len(data.ENSEMBLE)} ensemble methods refit on unit {u}'s steady records before "
            f"{load_field.TEST_FROM} (F6, F7), the same fits as the frozen benchmark predictions. They "
            "describe the unit as it ran in its training period.")


def _number(name: str, value) -> tuple[float | None, dict | None]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None, fail("bad_argument", f"{name} must be a number, not {value!r}.")
    if not np.isfinite(x):
        return None, fail("bad_argument", f"{name} must be a finite number.")
    return x, None


def _whatif_unit(unit):
    """(unit, fitted ensemble, None) or (None, None, error). Unit D is allowed: it has training data."""
    u = _unit(unit)
    if u is None:
        return None, None, _unknown_unit(unit)
    if _training(u).height < policy.MIN_RECORDS:
        return None, None, fail("too_few_records", f"unit {u} has fewer than {policy.MIN_RECORDS} steady "
                                "training records, too few to predict from.", files=(data.FIELD_FILE,),
                                rules=("F6", "F7"))
    return u, whatif.fitted(u), None


def _training_range(fit) -> dict:
    return {c: {"min": float(fit.X[:, i].min()), "max": float(fit.X[:, i].max())}
            for i, c in enumerate(whatif.INPUTS)}


def _range_text(u: str, c: str, r: dict) -> str:
    return f"{c} {_round(r['min'])} to {_round(r['max'])} {UNITS_OF[c]}"


def _outside_range(u: str, values: dict, ranges: dict) -> dict | None:
    """The refusal when a given input lies outside the unit's training range."""
    out = [c for c, v in values.items() if v is not None and not ranges[c]["min"] <= v <= ranges[c]["max"]]
    if not out:
        return None
    given = ", ".join(f"{c} {_round(values[c])}" for c in out)
    allowed = "; ".join(_range_text(u, c, ranges[c]) for c in whatif.INPUTS)
    return fail("outside_training_range",
                f"{given} is outside unit {u}'s training range ({allowed}). The models were fit on steady "
                f"records before {load_field.TEST_FROM} (F6, F7) and are not used outside them, because "
                "every method's error grows when it extrapolates.",
                files=(data.FIELD_FILE,), rules=("F6", "F7"))


def _training_record(fit, i: int) -> dict:
    row = fit.train.row(int(i), named=True)
    return {"timestamp": row["timestamp"], **{c: row[c] for c in whatif.INPUTS}, "measured_eff": row["eff_poly"]}


def _ensemble_at(fit, X) -> list[dict]:
    """Per row of X: each method's prediction, their median, lowest, highest and spread."""
    pred = fit.predict(X)
    out = []
    for i in range(len(np.atleast_2d(X))):
        vals = {m: float(p[i]) for m, p in pred.items() if np.isfinite(p[i])}
        v = list(vals.values())
        out.append({"predictions_eff": vals, "median_eff": float(np.median(v)), "lowest_eff": min(v),
                    "highest_eff": max(v), "spread_pp": (max(v) - min(v)) * 100.0,
                    "reference_eff": vals.get(data.REFERENCE)})
    return out


@tool
def predict_efficiency(unit: str, speed_rpm, flow_acfm, head_ft_lbf_lbm=None) -> dict:
    """What-if: the efficiency each ensemble method predicts at an operating point (speed, flow and
    optionally head) that need not have been recorded. Only inside the unit's training range and near
    its training records, where the models interpolate; otherwise refused (outside_training_range,
    no_nearby_training_data). Head left out: the median head of the nearest training records. Also
    returns the nearest training record and its measured efficiency. Works for units A to E."""
    u, fit, error = _whatif_unit(unit)
    if error:
        return error
    values = {}
    for name, v in (("speed_rpm", speed_rpm), ("flow_acfm", flow_acfm), ("head_ft_lbf_lbm", head_ft_lbf_lbm)):
        if v is None or v == "":
            values[name] = None
            continue
        values[name], error = _number(name, v)
        if error:
            return error
    ranges = _training_range(fit)
    error = _outside_range(u, values, ranges)
    if error:
        return error
    head_given = values["head_ft_lbf_lbm"] is not None
    if not head_given:
        values["head_ft_lbf_lbm"] = fit.default_head(values["speed_rpm"], values["flow_acfm"])
    X = np.array([[values[c] for c in whatif.INPUTS]])
    d, idx = fit.nearest(X)
    nearest = _training_record(fit, idx[0, 0])
    files = (data.FIELD_FILE,)
    if d[0, 0] > fit.threshold:
        point = ", ".join(f"{c} {_round(values[c])}" for c in whatif.INPUTS)
        near = ", ".join(f"{c} {_round(nearest[c])}" for c in whatif.INPUTS)
        return fail("no_nearby_training_data",
                    f"the point ({point}) is inside each input's training range, but unit {u} never ran near "
                    f"it before {load_field.TEST_FROM}: the nearest training record is {nearest['timestamp']} "
                    f"({near}). The models would extrapolate there, so no prediction is given.",
                    files=files, rules=("F6", "F7"))
    payload = {"unit": u, "inputs": values, "head_source": "given" if head_given else HEAD_SOURCE,
               **_ensemble_at(fit, X)[0], "nearest_training_record": nearest,
               "training_range": ranges, "basis": _basis(u)}
    return ok(_rounded(payload), files=files, rules=("F6", "F7"), timestamps=(nearest["timestamp"],))


def _crossings(flows: np.ndarray, curve: np.ndarray, usable: np.ndarray, target: float) -> list[float]:
    """Flows where the curve reaches target, linear between neighbouring usable grid points."""
    out = []
    for i in range(len(flows) - 1):
        if not (usable[i] and usable[i + 1]) or not (np.isfinite(curve[i]) and np.isfinite(curve[i + 1])):
            continue
        a, b = curve[i] - target, curve[i + 1] - target
        if a == 0:
            out.append(float(flows[i]))
        elif a * b < 0:
            out.append(float(flows[i] + (flows[i + 1] - flows[i]) * a / (a - b)))
    if usable[-1] and curve[-1] == target:
        out.append(float(flows[-1]))
    merged, step = [], (flows[1] - flows[0]) * policy.CROSSING_MERGE if len(flows) > 1 else 0.0
    for f in sorted(out):                       # wiggles around the target count as one crossing
        if merged and f - merged[-1][-1] <= step:
            merged[-1].append(f)
        else:
            merged.append([f])
    return [float(np.mean(g)) for g in merged]


def _intervals(flows: np.ndarray, mask: np.ndarray) -> list[dict]:
    """Runs of True in mask as flow intervals."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == len(mask) - 1):
            end = i if m else i - 1
            out.append({"min": float(flows[start]), "max": float(flows[end])})
            start = None
    return out


@tool
def find_flow_for_efficiency(unit: str, speed_rpm, target_eff_pct=None, change=None, change_unit=None,
                             from_flow_acfm=None, head_ft_lbf_lbm=None) -> dict:
    """What-if: at a fixed speed, the flow(s) where the ensemble's median predicted efficiency reaches a
    target. Give either target_eff_pct (an efficiency in percent, e.g. 76.5) or change with change_unit
    (percent = relative change, pp = percentage points; negative to reduce, e.g. change=-20 with
    change_unit=percent for 20% lower). The change is measured from from_flow_acfm if given, else from
    the best predicted efficiency at that speed. Flow is scanned only inside the unit's training range
    and near its training records; a target that cannot be reached there is refused
    (target_not_reachable) with the efficiency range that can be reached. Returns each crossing flow
    with the methods' range there, and the flow range over which the individual methods cross."""
    u, fit, error = _whatif_unit(unit)
    if error:
        return error
    speed, error = _number("speed_rpm", speed_rpm)
    if error:
        return error
    has_target, has_change = target_eff_pct not in (None, ""), change not in (None, "")
    if has_target == has_change:
        return fail("bad_argument", "give either target_eff_pct or change (with change_unit), not both or neither.")
    if has_change and change_unit not in CHANGE_UNITS:
        return fail("bad_argument", f"change_unit must be one of {', '.join(CHANGE_UNITS)}.")
    head = None
    if head_ft_lbf_lbm not in (None, ""):
        head, error = _number("head_ft_lbf_lbm", head_ft_lbf_lbm)
        if error:
            return error
    ranges = _training_range(fit)
    error = _outside_range(u, {"speed_rpm": speed, "head_ft_lbf_lbm": head}, ranges)
    if error:
        return error
    files = (data.FIELD_FILE,)

    q = ranges["flow_acfm"]
    flows = np.linspace(q["min"], q["max"], policy.FLOW_GRID)
    heads = (np.full(len(flows), head) if head is not None
             else np.array([fit.default_head(speed, f) for f in flows]))
    X = np.column_stack([np.full(len(flows), speed), flows, heads])
    usable = fit.supported(X)
    if not usable.any():
        speeds = np.unique(np.round(fit.X[:, 0], 3))
        near = sorted(speeds, key=lambda s: abs(s - speed))[:3]
        return fail("no_nearby_training_data",
                    f"unit {u} never ran near speed_rpm {_round(speed)} at any flow before {load_field.TEST_FROM}"
                    f"{' with that head' if head is not None else ''}. The nearest training speeds are "
                    f"{', '.join(str(_round(s)) for s in sorted(near))} rpm.", files=files, rules=("F6", "F7"))

    pred = fit.predict(X)
    stack = np.vstack([pred[m] for m in pred])
    median = np.nanmedian(stack, axis=0)
    curve = np.where(usable, median, np.nan)

    if from_flow_acfm not in (None, ""):
        start_flow, error = _number("from_flow_acfm", from_flow_acfm)
        if error:
            return error
        start_head = head if head is not None else fit.default_head(speed, start_flow)
        start_X = np.array([[speed, start_flow, start_head]])
        error = _outside_range(u, {"flow_acfm": start_flow}, ranges)
        if error:
            return error
        if not fit.supported(start_X)[0]:
            return fail("no_nearby_training_data",
                        f"unit {u} never ran near speed_rpm {_round(speed)} and flow_acfm {_round(start_flow)} "
                        f"before {load_field.TEST_FROM}, so there is no starting efficiency to change from.",
                        files=files, rules=("F6", "F7"))
        start_eff, start = _ensemble_at(fit, start_X)[0]["median_eff"], "given flow"
    else:
        i = int(np.nanargmax(curve))
        start_flow, start_eff = float(flows[i]), float(curve[i])
        start = "best predicted efficiency at this speed, inside the training data"

    if has_target:
        t, error = _number("target_eff_pct", target_eff_pct)
        if error:
            return error
        target, rule = t / 100.0, f"target_eff_pct {_round(t)}"
    else:
        c, error = _number("change", change)
        if error:
            return error
        target = start_eff * (1 + c / 100.0) if change_unit == "percent" else start_eff + c / 100.0
        rule = f"change {_round(c)} {change_unit} from {_round(start_eff)}"

    reach = {"min_eff": float(np.nanmin(curve)), "max_eff": float(np.nanmax(curve)),
             "usable_flow_ranges": _intervals(flows, usable)}
    found = _crossings(flows, curve, usable, target)
    if not found:
        spans = ", ".join(f"{_round(r['min'])} to {_round(r['max'])}" for r in reach["usable_flow_ranges"])
        return fail("target_not_reachable",
                    f"at speed_rpm {_round(speed)}, inside unit {u}'s training data the median predicted "
                    f"efficiency only ranges from {_round(reach['min_eff'])} to {_round(reach['max_eff'])} "
                    f"(flow_acfm {spans}). "
                    f"The target {_round(target)} ({rule}) is outside that, so finding its flow would mean "
                    "extrapolating.", files=files, rules=("F6", "F7"))

    crossings = []
    for f in found:
        h = head if head is not None else fit.default_head(speed, f)
        at = _ensemble_at(fit, np.array([[speed, f, h]]))[0]
        # where each method on its own reaches the target: the crossing nearest this one
        per_method = {}
        for m, p in pred.items():
            own = _crossings(flows, np.where(usable, p, np.nan), usable, target)
            if own:
                per_method[m] = min(own, key=lambda x: abs(x - f))
        crossings.append({"flow_acfm": f, "head_ft_lbf_lbm": h, "median_eff": at["median_eff"],
                          "lowest_eff": at["lowest_eff"], "highest_eff": at["highest_eff"],
                          "spread_pp": at["spread_pp"],
                          "side": "lower flow than start" if f < start_flow else "higher flow than start",
                          "methods_reaching_target": len(per_method),
                          "flow_range_across_methods": ({"min": min(per_method.values()),
                                                         "max": max(per_method.values())} if per_method else None)})
    payload = {"unit": u, "speed_rpm": speed, "target_eff": target, "target_rule": rule,
               "start": start, "start_flow_acfm": start_flow, "start_eff": start_eff,
               "head_source": "given" if head is not None else HEAD_SOURCE, "crossings": crossings[:MAX_ROWS],
               "reachable": reach, "ensemble": list(pred), "training_range": ranges, "basis": _basis(u)}
    return ok(_rounded(payload), files=files, rules=("F6", "F7"))


# ---------------------------------------------------------------------------
# 6. explain_rule
# ---------------------------------------------------------------------------
@functools.cache
def _rule_texts() -> dict[str, str]:
    """F1 to F7 from the load_field.py docstring, so the text cannot drift from the code."""
    found = re.findall(r"^  (F\d)  (.*?)(?=^  F\d  |^\S|\Z)", load_field.__doc__, re.M | re.S)
    return {rule: " ".join(text.split()) for rule, text in found}


def _rule_counts(rule: str, stats: dict) -> dict:
    """The numbers in load_field.json that belong to one rule."""
    if rule == "F6":
        out = {"steady": stats["steady"], "flagged_unsteady": stats["records"] - stats["steady"]}
        for u in data.UNITS:
            out[f"unit_{u}_flagged_unsteady"] = stats[f"unit_{u}_records"] - stats[f"unit_{u}_steady"]
        return out
    if rule == "F7":
        return {"steady_train": stats["steady_train"], "steady_test": stats["steady_test"],
                "test_period_from": load_field.TEST_FROM}
    # F2 to F5: the records the rule dropped
    return {k: v for k, v in stats.items() if k.startswith(f"{rule}_")}


@tool
def explain_rule(rule_id: str) -> dict:
    """The text of a field loader rule (F1 to F7) and how many records it dropped or flagged."""
    rule = str(rule_id).strip().upper()
    texts = _rule_texts()
    if rule not in texts:
        return fail("unknown_rule", f"rule {rule_id!r} does not exist. Rules are {', '.join(RULE_IDS)}.")
    stats = data.load_field_stats()
    return ok({"rule": rule, "text": texts[rule], "counts": _rule_counts(rule, stats),
               "records_kept": stats["records"]},
              files=(common.ROOT / "load_field.py", data.LOAD_FIELD_STATS), rules=(rule,))
