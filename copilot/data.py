"""Inputs for the copilot tools: the field records and the field efficiency predictions.

    uv run python -m copilot.data

Reads processed/field.parquet (load_field.py) and processed/predictions.parquet (model.py).
Writes nothing.

Each file is read again when its modification time changes, so a new model.py run shows up
without restarting the app.

Terms:
  reference model     the linear fit, called "baseline" in predictions.parquet for field units
  expected efficiency what the reference model predicts for a record
  deviation           expected minus measured, in percentage points. Positive means the unit
                      ran below what its training-period model expects
  spread              highest minus lowest ensemble prediction, in percentage points
"""
import json
from pathlib import Path

import polars as pl

import common
import load_field
import model

FIELD_FILE = load_field.FIELD_FILE
PREDICTIONS_FILE = model.PREDICTIONS_FILE
LOAD_FIELD_STATS = common.RESULTS / "load_field.json"   # the per-rule counts load_field.py writes
FIELD_PREFIX = "utgca_unit_"
UNITS = ("A", "B", "C", "D", "E")

REFERENCE = "baseline"
# Every independent method model.py fits. spline_gp is left out: it is (tps + gp) / 2,
# so it always lies between them and would count the same opinion twice.
ENSEMBLE = ("baseline", "poly", "fanlaw_poly", "tps", "gp", "mlp", "svr", "gbt")


class MissingInput(Exception):
    """An input file is missing. The message says which stage writes it."""


_cache: dict[str, tuple[tuple, object]] = {}


def _stamp(*paths: Path) -> tuple:
    """Modification times of the files, the key that tells a cached value is stale."""
    for path in paths:
        if not path.exists():
            stage = "model.py" if path == PREDICTIONS_FILE else "load_field.py"
            raise MissingInput(f"{path.name} not found. Run {stage} first.")
    return tuple(path.stat().st_mtime_ns for path in paths)


def _cached(name: str, paths: tuple[Path, ...], build):
    """Returns build(), reusing the last result while none of the files has changed."""
    stamp = _stamp(*paths)
    hit = _cache.get(name)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    value = build()
    _cache[name] = (stamp, value)
    return value


def field() -> pl.DataFrame:
    """Every field record, steady or not, train or test. Key: unit + timestamp."""
    return _cached("field", (FIELD_FILE,), lambda: pl.read_parquet(FIELD_FILE))


def load_field_stats() -> dict:
    """How many records each loader rule dropped or flagged (results/load_field.json)."""
    return _cached("load_field_stats", (LOAD_FIELD_STATS,),
                   lambda: json.loads(LOAD_FIELD_STATS.read_text()))


def _read_predictions() -> pl.DataFrame:
    p = pl.read_parquet(PREDICTIONS_FILE)
    p = p.filter(pl.col("map_id").str.starts_with(FIELD_PREFIX), pl.col("target") == "eff")
    return p.select(
        unit=pl.col("map_id").str.strip_prefix(FIELD_PREFIX),
        # model.run_field_unit builds point_id as "<map_id>_<timestamp>"
        timestamp=pl.col("point_id").str.strip_prefix(pl.col("map_id") + "_"),
        method="method",
        measured_eff="y_true",
        predicted_eff=pl.col("y_pred").fill_nan(None),    # a failed fit is NaN, make it null
    )


def predictions() -> pl.DataFrame:
    """Field efficiency predictions, one row per unit, timestamp and method."""
    return _cached("predictions", (PREDICTIONS_FILE,), _read_predictions)


def methods_present() -> list[str]:
    return sorted(predictions()["method"].unique().to_list())


def missing_methods() -> list[str]:
    """Ensemble methods with no field predictions, for example after model.py --methods."""
    present = set(methods_present())
    return [m for m in ENSEMBLE if m not in present]


def _build_deviations() -> pl.DataFrame:
    p = predictions().filter(pl.col("method").is_in(ENSEMBLE))
    wide = p.pivot(on="method", index=["unit", "timestamp", "measured_eff"],
                   values="predicted_eff", aggregate_function=None)
    members = [m for m in ENSEMBLE if m in wide.columns]
    if REFERENCE not in members:
        raise MissingInput("predictions.parquet has no reference model (baseline). Run model.py.")
    wide = wide.with_columns(
        expected_eff=pl.col(REFERENCE),
        ensemble_min_eff=pl.min_horizontal(members),
        ensemble_max_eff=pl.max_horizontal(members),
        n_methods=pl.sum_horizontal(pl.col(m).is_not_null().cast(pl.Int32) for m in members),
    ).with_columns(
        deviation_pp=(pl.col("expected_eff") - pl.col("measured_eff")) * 100.0,
        spread_pp=(pl.col("ensemble_max_eff") - pl.col("ensemble_min_eff")) * 100.0,
    )
    # bring in the record's split and steady flag, so the tests can check F6 and F7
    flags = field().select("unit", "timestamp", "split", "steady")
    wide = wide.join(flags, on=["unit", "timestamp"], how="left")
    front = ["unit", "timestamp", "split", "steady", "measured_eff", "expected_eff", "deviation_pp",
             "ensemble_min_eff", "ensemble_max_eff", "spread_pp", "n_methods"]
    return wide.select(front + members).sort("unit", "timestamp")


def deviations() -> pl.DataFrame:
    """One row per unit and test timestamp: measured, expected, deviation, ensemble range, spread,
    and each ensemble method's prediction in its own column."""
    return _cached("deviations", (PREDICTIONS_FILE, FIELD_FILE), _build_deviations)


def main():
    table = deviations()
    counts = (pl.DataFrame({"unit": list(UNITS)})
              .join(table.group_by("unit").agg(rows=pl.len(),
                                               first=pl.col("timestamp").min(),
                                               last=pl.col("timestamp").max(),
                                               mean_deviation_pp=pl.col("deviation_pp").mean(),
                                               mean_spread_pp=pl.col("spread_pp").mean()),
                    on="unit", how="left")
              .with_columns(pl.col("rows").fill_null(0)))
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True, float_precision=2, tbl_width_chars=200):
        print("Deviation table, rows per unit")
        print(counts)
    print(f"\nensemble: {', '.join(ENSEMBLE)}")
    print(f"missing ensemble methods: {missing_methods() or 'none'}")
    print(f"rows not found in field.parquet: {table.filter(pl.col('split').is_null()).height}")
    print(f"rows outside steady test records: "
          f"{table.filter((pl.col('split') != 'test') | ~pl.col('steady')).height}")
    print(f"rows with fewer than {len(ENSEMBLE)} methods: "
          f"{table.filter(pl.col('n_methods') < len(ENSEMBLE)).height}")


if __name__ == "__main__":
    main()
