"""Stage: the gate. processed/records_*.parquet -> clean.parquet and quarantine.parquet.

    uv run python validate.py

Two questions, kept apart:

  the point rules    is this point fit to train on? A positive speed, flow and head, an
                     efficiency between 0 and 1 if there is one, and no second copy of the
                     same point (same map, speed, flow and head). A point that fails is moved
                     to quarantine.parquet with the reason. It is never deleted. Points a
                     loader already rejected (processed/rejected_*.parquet, such as DATED
                     rule D8) join the quarantine with their own reason.

  the schemas        did the stages keep the contract in common.py? Column names, types,
                     allowed values, unique keys, and every line and point pointing at a row
                     that exists. A failure here is a bug in a loader or in build.py, so the
                     run stops.

main() runs the point rules on the loaders' records, before build.py. It also breaks five
good rows on purpose (results/gate_demo.txt), and the gate must catch all five. tables()
checks the three contract tables after build.py. pipeline.py calls both.

What the gate allows on purpose: a null efficiency (the source gave none at that flow) and a
speed line with a single point (it gets no zone).
"""

import json

import pandera.polars as pa
import polars as pl

import common

CLEAN_FILE = common.PROCESSED / "clean.parquet"
REQUIRED = ("speed_rpm", "flow_acfm", "head_ft_lbf_lbm")      # may not be null. eff_poly may.
SAME_POINT = ["map_id", "speed_rpm", "flow_acfm", "head_ft_lbf_lbm"]
REASON_DUPLICATE = "second copy of a point already on this line"


def reason_out_of_range(column: str) -> str:
    low, high = common.PLAUSIBLE[column]
    return f"{column} missing or not above {low:g}" if high is None else f"{column} outside {low:g} to {high:g}"


def with_reasons(records: pl.DataFrame) -> pl.DataFrame:
    """Adds a reason column: empty for a point that passes, else why it fails.
    Assigned least specific first, so the most specific complaint is the one that stays."""
    reason = pl.when(~pl.struct(SAME_POINT).is_first_distinct()).then(pl.lit(REASON_DUPLICATE)).otherwise(pl.lit(""))
    for column, (low, high) in common.PLAUSIBLE.items():
        value = pl.col(column)
        bad = value.is_nan() | value.is_infinite() | (value <= low)
        if high is not None:
            bad = bad | (value > high)
        if column in REQUIRED:
            bad = bad | value.is_null()
        reason = pl.when(bad.fill_null(False)).then(pl.lit(reason_out_of_range(column))).otherwise(reason)
    return records.with_columns(reason=reason)


def schema(columns: dict, checks: dict, nullable: tuple = ()) -> pa.DataFrameSchema:
    """A pandera schema from one of the column dictionaries in common.py.
    strict=True rejects a column nobody declared."""
    return pa.DataFrameSchema(
        {name: pa.Column(dtype, checks.get(name), nullable=name in nullable) for name, dtype in columns.items()},
        strict=True,
    )


RECORDS_SCHEMA = schema(
    common.RECORDS,
    {"source": pa.Check.isin(list(common.SOURCES)), "kind": pa.Check.isin(list(common.KINDS)),
     "speed_rpm": pa.Check.gt(0), "flow_acfm": pa.Check.gt(0), "head_ft_lbf_lbm": pa.Check.gt(0),
     "eff_poly": pa.Check.in_range(0, 1, include_min=False)},
    nullable=("eff_poly",),
)
MAPS_SCHEMA = schema(
    common.MAPS,
    {"source": pa.Check.isin(list(common.SOURCES)), "kind": pa.Check.isin(list(common.KINDS))},
)
LINES_SCHEMA = schema(
    common.LINES,
    {"speed_rpm": pa.Check.gt(0), "n_points": pa.Check.ge(1), "surge_flow_acfm": pa.Check.gt(0),
     "choke_flow_acfm": pa.Check.gt(0)},
)
POINTS_SCHEMA = schema(
    common.POINTS,
    {"speed_rpm": pa.Check.gt(0), "flow_acfm": pa.Check.gt(0), "head_ft_lbf_lbm": pa.Check.gt(0),
     "hnn": pa.Check.gt(0), "eff_poly": pa.Check.in_range(0, 1, include_min=False),
     "zone": pa.Check.isin(list(common.ZONES))},
    nullable=("eff_poly", "zone"),
)


def must_pass(name: str, frame: pl.DataFrame, table_schema: pa.DataFrameSchema) -> None:
    """lazy=True collects every failure, so the message lists all of them, not just the first."""
    try:
        table_schema.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as err:
        print(err.failure_cases)
        raise SystemExit(f"{name} does not keep the contract in common.py. Fix the stage that wrote it.")


def demonstrate(kept: pl.DataFrame) -> str:
    """Break five good points on purpose and show the rules catch each one.
    A gate nobody has watched fail is a gate nobody knows is connected."""
    good = kept.head(6)
    broken = pl.concat([
        good.slice(0, 1).with_columns(speed_rpm=pl.lit(0.0)),
        good.slice(1, 1).with_columns(flow_acfm=pl.lit(-5.0)),
        good.slice(2, 1).with_columns(head_ft_lbf_lbm=pl.lit(None, dtype=pl.Float64)),
        good.slice(3, 1).with_columns(eff_poly=pl.lit(1.2)),
        good.slice(4, 2),                 # two good points ...
        good.slice(5, 1),                 # ... and a second copy of the last one
    ])
    out = with_reasons(broken)
    damage = ["speed set to 0", "flow set to -5", "head removed", "efficiency set to 1.2",
              "left alone", "left alone", "second copy of the row above"]
    lines = ["Seven rows: four broken on purpose, two left alone, one duplicated.", ""]
    for what, reason in zip(damage, out["reason"].to_list()):
        lines.append(f"  {what:<32} -> {reason or 'passes'}")
    caught = sum(1 for r in out["reason"].to_list() if r)
    lines += ["", f"caught {caught} of 5 damaged rows, and passed {7 - caught} of 2 good rows"]
    assert caught == 5, "the gate missed a row that was broken on purpose"
    return "\n".join(lines) + "\n"


def main():
    """The point rules, on the loaders' records."""
    common.ensure_dirs()
    paths = sorted(common.PROCESSED.glob("records_*.parquet"))
    if not paths:
        raise SystemExit("no processed/records_*.parquet yet. Run a loader first, e.g. load_vendor.py")
    records = pl.concat([pl.read_parquet(p) for p in paths])

    flagged = with_reasons(records)
    kept = flagged.filter(pl.col("reason") == "").drop("reason")
    quarantined = flagged.filter(pl.col("reason") != "")
    # points a loader already rejected, with its reason (for example DATED rule D8)
    rejected = [pl.read_parquet(p) for p in sorted(common.PROCESSED.glob("rejected_*.parquet"))]
    quarantined = pl.concat([quarantined, *rejected])
    assert kept.height + quarantined.height == records.height + sum(r.height for r in rejected), \
        "kept + quarantined must equal records in plus loader rejections"

    must_pass("clean.parquet", kept, RECORDS_SCHEMA)
    kept.write_parquet(CLEAN_FILE)
    quarantined.write_parquet(common.QUARANTINE_FILE)

    by_reason = dict(quarantined.group_by("reason").len().sort("reason").iter_rows())
    by_source = dict(quarantined.group_by("source").len().sort("source").iter_rows())
    stats = {
        "records_in": records.height,
        "kept": kept.height,
        "quarantined": quarantined.height,
        "quarantine_by_reason": by_reason,
        "quarantine_by_source": by_source,
        "kept_with_null_efficiency": kept["eff_poly"].null_count(),
    }
    (common.RESULTS / "validate.json").write_text(json.dumps(stats, indent=2))
    (common.RESULTS / "gate_demo.txt").write_text(demonstrate(kept))

    for key in ("records_in", "kept", "quarantined", "kept_with_null_efficiency"):
        print(f"  {key:<32} {stats[key]:>8,}")
    for reason, count in by_reason.items():
        print(f"    {reason:<50} {count:>6,}")
    print("  gate demonstration in results/gate_demo.txt")


def tables():
    """The schemas, on the three contract tables that build.py wrote."""
    maps = pl.read_parquet(common.MAPS_FILE)
    lines = pl.read_parquet(common.LINES_FILE)
    points = pl.read_parquet(common.POINTS_FILE)

    must_pass("maps.parquet", maps, MAPS_SCHEMA)
    must_pass("lines.parquet", lines, LINES_SCHEMA)
    must_pass("points.parquet", points, POINTS_SCHEMA)

    # Keys are unique, and every row points at a row that exists.
    assert maps["map_id"].n_unique() == maps.height, "map_id repeats in maps"
    assert lines["line_id"].n_unique() == lines.height, "line_id repeats in lines"
    assert points["point_id"].n_unique() == points.height, "point_id repeats in points"
    assert lines.join(maps, on="map_id", how="anti").height == 0, "a line names a map that does not exist"
    assert points.join(lines, on="line_id", how="anti").height == 0, "a point names a line that does not exist"
    assert maps.join(lines, on="map_id", how="anti").height == 0, "a map has no lines"
    assert lines["n_points"].sum() == points.height, "n_points in lines does not add up to the points"
    assert points.height == pl.read_parquet(CLEAN_FILE).height, "points must equal the kept records"

    print(f"  maps {maps.height:,}, lines {lines.height:,}, points {points.height:,}: the contract holds")


if __name__ == "__main__":
    main()
    if common.POINTS_FILE.exists():
        tables()
