"""Shared paths and the data contract.

Every stage imports from here, so each location, column name and rule lives in one place.
The three tables in processed/ are what the models, the evaluation and the LLM interface read.
Adding a column later is safe. Renaming or removing one breaks their code.
"""
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"            # downloaded by fetch.py, not committed
RAW = ROOT / "raw"              # hand transcriptions, committed
PROCESSED = ROOT / "processed"  # stage outputs
RESULTS = ROOT / "results"      # the numbers behind the report

MAPS_FILE = PROCESSED / "maps.parquet"
LINES_FILE = PROCESSED / "lines.parquet"
POINTS_FILE = PROCESSED / "points.parquet"
QUARANTINE_FILE = PROCESSED / "quarantine.parquet"

# Allowed values. The gate rejects anything else.
SOURCES = ("nasa_tp1337", "nasa_rotor37", "petrobras_vendor", "dated", "ncp01")
KINDS = ("measured", "vendor", "simulated")
ZONES = ("near_surge", "mid_map", "near_choke")

# Rules.
# Surge point of a speed line: its lowest measured flow. Choke point: its highest.
ZONE_FRACTION = 0.10   # near surge: lowest 10% of a line's flow range. Near choke: highest 10%. Mid-map: the rest.

# What every loader writes to processed/records_<source>.parquet:
# one row per operating point, already converted to US units. build.py reads all of them.
RECORDS = {
    "map_id": pl.String,
    "source": pl.String,            # one of SOURCES
    "kind": pl.String,              # one of KINDS
    "machine_id": pl.String,
    "speed_rpm": pl.Float64,
    "flow_acfm": pl.Float64,
    "head_ft_lbf_lbm": pl.Float64,
    "eff_poly": pl.Float64,         # null if the source gives no efficiency at this flow
    "eff_interpolated": pl.Boolean,
    "source_row": pl.Int64,
}

# Tables: column name -> type, in file order. All units are US.
RECORDS = {
    "map_id": pl.String,
    "source": pl.String,            # one of SOURCES
    "kind": pl.String,              # one of KINDS
    "machine_id": pl.String,
    "speed_rpm": pl.Float64,
    "flow_acfm": pl.Float64,
    "head_ft_lbf_lbm": pl.Float64,
    "eff_poly": pl.Float64,         # null if the source gives no efficiency at this flow
    "eff_interpolated": pl.Boolean,
    "source_row": pl.Int64,
}

# One row per compressor map.
MAPS = {
    "map_id": pl.String,        # e.g. "nasa_tp1337_stage35_rotor"
    "source": pl.String,        # one of SOURCES
    "kind": pl.String,          # one of KINDS
    "machine_id": pl.String,    # the physical machine or geometry. Maps that share one are not independent.
}

# One row per speed line. Lines are numbered in order of speed.
LINES = {
    "line_id": pl.String,           # map_id + "_L000", "_L001", ...
    "map_id": pl.String,
    "speed_rpm": pl.Float64,
    "n_points": pl.Int64,
    "surge_flow_acfm": pl.Float64,  # lowest measured flow on the line
    "choke_flow_acfm": pl.Float64,  # highest measured flow on the line
}

# One row per operating point. Points are numbered in order of flow, so P000 is the surge point.
POINTS = {
    "point_id": pl.String,          # line_id + "_P000", "_P001", ...
    "line_id": pl.String,
    "map_id": pl.String,
    "speed_rpm": pl.Float64,
    "flow_acfm": pl.Float64,        # inlet volume flow
    "head_ft_lbf_lbm": pl.Float64,  # polytropic head
    "hnn": pl.Float64,              # head / speed^2
    "eff_poly": pl.Float64,         # polytropic efficiency, as a fraction from 0 to 1. Null if unknown.
    "eff_interpolated": pl.Boolean, # True if efficiency was interpolated to this flow (vendor curves)
    "zone": pl.String,              # one of ZONES. Null on a line with a single point.
    "source_row": pl.Int64,         # row in the source file, to trace a value back
}

# Plausible ranges for the gate: (low, high). None means no bound on that side.
PLAUSIBLE = {
    "speed_rpm": (0.0, None),
    "flow_acfm": (0.0, None),
    "head_ft_lbf_lbm": (0.0, None),
    "eff_poly": (0.0, 1.0),
}


def ensure_dirs() -> None:
    """Stages call this before they write. processed/ and results/ are not in git."""
    for directory in (PROCESSED, RESULTS):
        directory.mkdir(parents=True, exist_ok=True)