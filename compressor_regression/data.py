"""Load the unified compressor-map dataset and prepare per-map regression tasks.

Column conventions (US units, POLYTROPIC head and efficiency everywhere):
  speed  rpm (or % Nc for the unscaled NASA map)
  acfm   actual inlet volume flow, ft^3/min
  mass   mass flow, lbm/min
  head   polytropic head, ft*lbf/lbm
  hnn    head / speed^2
  eff    polytropic efficiency, fraction
  pr     pressure ratio
"""
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
# repo layout: <root>/processed ; local workspace layout: <root>/compressor_data/processed
PROCESSED = next((p for p in (_ROOT / "processed", _ROOT / "compressor_data" / "processed") if p.exists()),
                 _ROOT / "processed")
DATA_CSV = PROCESSED / "all_maps_long.csv"          # vendor / model / NASA-generic maps
REAL_CSV = PROCESSED / "real_maps_long.csv"         # measured: NASA axial tests + field data

TASKS = {
    # Speed vs Head vs HNN  -> ACFM
    "flow": dict(inputs=["speed", "head", "hnn"], target="acfm"),
    # Speed vs Flow vs Head -> Efficiency
    "eff": dict(inputs=["speed", "acfm", "head"], target="eff"),
}


def load_all(which="maps"):
    """which: "maps" (139 open maps), "real" (measured data), or "all"."""
    parts = []
    if which in ("maps", "all"):
        parts.append(pd.read_csv(DATA_CSV))
    if which in ("real", "all"):
        parts.append(pd.read_csv(REAL_CSV))
    df = pd.concat(parts, ignore_index=True)
    if "line_id" not in df:
        df["line_id"] = np.nan
    df["line_id"] = df.line_id.fillna(df.speed)       # speed line = constant speed by default
    return df.rename(columns={"flow_acfm": "acfm", "head_ftlbf_lbm": "head",
                              "efficiency": "eff", "mass_lbm_min": "mass",
                              "pressure_ratio": "pr", "zrt_m_ftlbf_lbm": "zrt_m"})


def map_frame(df, map_id):
    g = df[df.map_id == map_id].copy()
    g = g.sort_values(["speed", "acfm"]).reset_index(drop=True)
    return g


def speed_lines(g):
    return np.sort(g.speed.unique())


def vendor_like(g, n_lines=7, pts_per_line=12, rel_range=(0.45, 1.0)):
    """Thin a dense model map down to something that looks like vendor data.

    Vendor curves typically have 5-7 speed lines of ~10-15 points. Dense DATED
    maps (25-40 lines x ~13 pts) would make every method look good, so the
    benchmark uses this thinned version by default. The surge point (lowest
    flow) and the highest-flow point of each line are always kept.
    """
    sp = speed_lines(g)
    rel = sp / sp.max()
    sp = sp[(rel >= rel_range[0]) & (rel <= rel_range[1])]
    if len(sp) > n_lines:
        sp = sp[np.unique(np.round(np.linspace(0, len(sp) - 1, n_lines)).astype(int))]
    out = []
    for s in sp:
        line = g[g.speed == s].sort_values("acfm")
        if len(line) > pts_per_line:
            idx = np.unique(np.round(np.linspace(0, len(line) - 1, pts_per_line)).astype(int))
            line = line.iloc[idx]
        out.append(line)
    return pd.concat(out, ignore_index=True)


def is_dense(g):
    # only the DATED model maps are dense grids worth thinning
    return g.source.iloc[0] == "dated_zenodo" and g.speed.nunique() > 12


def prepare_map(df, map_id, dense=False):
    g = map_frame(df, map_id)
    if is_dense(g) and not dense:
        g = vendor_like(g)
    return g


def task_xy(g, task):
    spec = TASKS[task]
    cols = spec["inputs"] + [spec["target"]]
    d = g.dropna(subset=cols)
    return d, d[spec["inputs"]], d[spec["target"]].to_numpy(float)
