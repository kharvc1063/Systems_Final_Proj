"""Scores the field-unit predictions: how well each method predicts efficiency and flow
on the test period (from 1 July 2020), unit by unit.

    uv run python field_scores.py

Run model.py first (all sources, or --sources petrobras_field).
Reads processed/predictions.parquet and processed/field.parquet.
Writes results/field_scores.json. Changes nothing else.

Errors use the same units as model.score: flow in percent of the measured flow,
efficiency in percentage points. Bias is predicted minus measured, so a positive
efficiency bias means the unit ran below what its training-period model expects.
"""
import json

import polars as pl

import common
import load_field
import model

FIELD_PREFIX = "utgca_unit_"
OUT_FILE = common.RESULTS / "field_scores.json"


def steady_counts() -> pl.DataFrame:
    """Steady records per unit in the train and test periods (rules F6 and F7)."""
    field = pl.read_parquet(load_field.FIELD_FILE).filter(pl.col("steady"))
    counts = field.group_by("unit").agg(
        steady_train=(pl.col("split") == "train").sum(),
        steady_test=(pl.col("split") == "test").sum(),
    )
    return counts.sort("unit")


def errors(predictions: pl.DataFrame) -> pl.DataFrame:
    """Mean absolute error and mean bias per unit, target and method."""
    field = predictions.filter(pl.col("map_id").str.starts_with(FIELD_PREFIX))
    signed = pl.col("y_pred") - pl.col("y_true")
    field = field.with_columns(
        unit=pl.col("map_id").str.replace(FIELD_PREFIX, ""),
        signed=pl.when(pl.col("target") == "flow").then(signed / pl.col("y_true") * 100.0)
                 .otherwise(signed * 100.0),
    )
    return (field.group_by("unit", "target", "method")
            .agg(mae=pl.col("signed").abs().mean(), bias=pl.col("signed").mean(), n_test=pl.len())
            .sort("unit", "target", "method"))


def why_missing(row: dict) -> str:
    """The rule in model.run_fold that skips a unit."""
    if row["steady_test"] == 0:
        return "no steady records in the test period"
    if row["steady_train"] < 2:
        return "fewer than 2 steady records in the training period"
    return "unknown, check model.py output"


def main():
    if not model.PREDICTIONS_FILE.exists():
        raise SystemExit("no processed/predictions.parquet yet. Run model.py first.")
    common.ensure_dirs()

    counts = steady_counts()
    scores = errors(pl.read_parquet(model.PREDICTIONS_FILE))
    predicted = set(scores["unit"].to_list())

    units = {}
    for row in counts.iter_rows(named=True):
        units[row["unit"]] = {
            "steady_train": row["steady_train"],
            "steady_test": row["steady_test"],
            "has_predictions": row["unit"] in predicted,
            "reason": None if row["unit"] in predicted else why_missing(row),
        }

    best = {}
    for (unit, target), rows in scores.partition_by(["unit", "target"], as_dict=True).items():
        top = rows.sort("mae").row(0, named=True)
        baseline = rows.filter(pl.col("method") == "baseline").row(0, named=True)
        best.setdefault(unit, {})[target] = {
            "best_method": top["method"], "best_mae": round(top["mae"], 3),
            "baseline_mae": round(baseline["mae"], 3), "baseline_bias": round(baseline["bias"], 3),
        }

    OUT_FILE.write_text(json.dumps({
        "units": units,
        "best": dict(sorted(best.items())),
        "scores": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                   for r in scores.iter_rows(named=True)],
    }, indent=2))

    # ASCII tables, so the output prints in any Windows console
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_hide_column_data_types=True,
                   tbl_hide_dataframe_shape=True, tbl_rows=50, float_precision=2):
        print("\nSteady records per unit")
        print(counts)
        for unit, info in units.items():
            if not info["has_predictions"]:
                print(f"  unit {unit}: no predictions, {info['reason']}")
        for target, label in (("eff", "percentage points"), ("flow", "percent")):
            rows = scores.filter(pl.col("target") == target)
            print(f"\n{target}: mean absolute error, {label} (rows: method, columns: unit)")
            print(rows.pivot(on="unit", index="method", values="mae", sort_columns=True).sort("method"))
        print("\neff: mean bias, predicted minus measured (positive = below baseline)")
        eff = scores.filter(pl.col("target") == "eff")
        print(eff.pivot(on="unit", index="method", values="bias", sort_columns=True).sort("method"))
    print(f"\n  saved to {OUT_FILE.relative_to(common.ROOT)}")


if __name__ == "__main__":
    main()