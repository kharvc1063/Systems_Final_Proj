"""Stage: DATED simulated maps -> processed/records_dated.parquet.

    uv run python load_dated.py

DATED gives isentropic head and efficiency for real gases. The contract needs polytropic
values, so each point's outlet state is found with CoolProp, the same property library the
DATED authors used.

Rules, each one counted in results/load_dated.json:
  D1  keep converged points only (comp_valid)
  D2  drop points with efficiency outside 0 to 1 or pressure ratio below 1.0005
  D3  a map is one geometry at one inlet condition (fluid, in_T, in_P),
      named dated_g<geometry>_c<inlet condition number>_<fluid>
  D4  a speed line is one tip Mach number; keep lines with 4 or more points
  D5  keep maps with 4 or more such lines
  D6  polytropic exponent n = ln(P2/P1) / ln(rho2/rho1), between the inlet and outlet total states
      polytropic head = n/(n-1) * (P2/rho2 - P1/rho1), with no Schultz correction
      polytropic efficiency = polytropic head / actual enthalpy rise
  D7  a point CoolProp cannot solve keeps its row with a null head and efficiency
  D8  a point whose polytropic efficiency is below DATED's isentropic efficiency cannot be a
      compression. It is written to processed/rejected_dated.parquet with the reason, and
      validate.py adds it to the quarantine

Checks that stop the run: the counts after D1 to D5 must match the proposal (134 maps,
3,721 lines, 49,745 points), each speed line must have one speed, and CoolProp must
reproduce DATED's own isentropic head (median relative difference below 0.001).
"""

import json
import math

import numpy as np
import polars as pl

import common
import convert

MAP = ["geom_id", "fluid", "in_T", "in_P"]
EXPECTED = {"maps": 134, "lines": 3721, "points": 49745}     # the counts in the proposal


def select_points(df: pl.DataFrame) -> pl.DataFrame:
    """Rules D1 to D5."""
    return (
        df.filter(
            pl.col("comp_valid")
            & pl.col("comp_eta_tt").is_between(0, 1)
            & (pl.col("comp_pr") >= 1.0005)
        )
        .with_columns(n_on_line=pl.len().over(MAP + ["in_mach_tip"]))
        .filter(pl.col("n_on_line") >= 4)
        .with_columns(n_lines=pl.col("in_mach_tip").n_unique().over(MAP))
        .filter(pl.col("n_lines") >= 4)
        .sort(MAP + ["in_mach_tip", "calc_m_f"])
    )


def coolprop(output, name1, values1, name2, values2, fluid):
    """CoolProp for arrays. A state it cannot solve comes back as NaN."""
    from CoolProp.CoolProp import PropsSI

    values1 = np.asarray(values1, dtype=float)
    values2 = np.asarray(values2, dtype=float)
    try:
        out = np.asarray(PropsSI(output, name1, values1, name2, values2, fluid), dtype=float)
    except ValueError:
        out = np.full(len(values1), np.nan)
        for i in range(len(values1)):
            try:
                out[i] = PropsSI(output, name1, float(values1[i]), name2, float(values2[i]), fluid)
            except ValueError:
                pass
    out[~np.isfinite(out)] = np.nan
    return out


def to_polytropic(c: dict, props=coolprop) -> dict:
    """Rule D6, for arrays of points. c holds the DATED columns as NumPy arrays."""
    n = len(c["in_P"])
    head_poly = np.full(n, np.nan)       # J/kg
    eff_poly = np.full(n, np.nan)
    head_isen_check = np.full(n, np.nan)
    rho1_check = np.full(n, np.nan)

    p1, t1, rho1 = c["in_P"], c["in_T"], c["in0_rho"]
    p2 = c["comp_pr"] * p1
    dh = c["comp_power"] / c["calc_m_f"]                      # actual enthalpy rise, J/kg

    for fluid in sorted(set(c["fluid"])):
        m = c["fluid"] == fluid
        name = fluid.upper()                                  # as the DATED authors call CoolProp
        h1 = props("H", "P", p1[m], "T", t1[m], name)
        s1 = props("S", "P", p1[m], "T", t1[m], name)
        rho2 = props("D", "P", p2[m], "H", h1 + dh[m], name)

        exponent = np.log(p2[m] / p1[m]) / np.log(rho2 / rho1[m])           # n
        head_poly[m] = exponent / (exponent - 1.0) * (p2[m] / rho2 - p1[m] / rho1[m])
        eff_poly[m] = head_poly[m] / dh[m]

        # Two checks that the states are set up the way DATED set them up.
        head_isen_check[m] = props("H", "P", p2[m], "S", s1, name) - h1
        rho1_check[m] = props("D", "P", p1[m], "T", t1[m], name)

    head_isen = c["comp_head"] * c["calc_tip_speed"] ** 2     # what DATED reports
    return {
        "head_poly_j_kg": head_poly,
        "eff_poly": eff_poly,
        "isen_head_rel_diff": np.abs(head_isen_check / head_isen - 1.0),
        "rho1_rel_diff": np.abs(rho1_check / rho1 - 1.0),
    }


def map_ids(geom, fluid, in_t, in_p) -> list[str]:
    """dated_g<geometry>_c<inlet condition number within the geometry>_<fluid>, one per point."""
    number: dict[tuple, int] = {}
    seen: dict[int, int] = {}
    for key in sorted(set(zip(geom, fluid, in_t, in_p))):
        seen[key[0]] = seen.get(key[0], 0) + 1
        number[key] = seen[key[0]]
    return [f"dated_g{g:02d}_c{number[(g, f, t, p)]:02d}_{f}" for g, f, t, p in zip(geom, fluid, in_t, in_p)]


def main():
    common.ensure_dirs()
    df = pl.read_parquet(common.DATA / "dated" / "dated_real_map.parquet")
    kept = select_points(df)

    c = {name: kept[name].to_numpy() for name in
         ["in_T", "in_P", "in0_rho", "comp_pr", "comp_power", "calc_m_f", "comp_head",
          "calc_tip_speed", "calc_n_rot", "comp_eta_tt"]}
    c["fluid"] = np.array(kept["fluid"].to_list())
    geom = kept["geom_id"].to_list()
    ids = map_ids(geom, kept["fluid"].to_list(), kept["in_T"].to_list(), kept["in_P"].to_list())
    speed_rpm = c["calc_n_rot"] * 60.0 / (2.0 * math.pi)     # calc_n_rot is in rad/s

    stats = {
        "rows_in_file": df.height,
        "D1_converged": df.filter(pl.col("comp_valid")).height,
        "points": kept.height,
        "lines": kept.select(MAP + ["in_mach_tip"]).n_unique(),
        "maps": len(set(ids)),
    }
    for key, value in EXPECTED.items():
        assert stats[key] == value, f"{key}: got {stats[key]:,}, the proposal says {value:,}"
    # A speed line has one speed: within each (map, tip Mach) group, calc_n_rot must not vary.
    per_line = pl.DataFrame({"id": ids, "mach": kept["in_mach_tip"].to_list(),
                             "n": c["calc_n_rot"]}).group_by(["id", "mach"]).agg(
                                 pl.col("n").max() - pl.col("n").min()).get_column("n")
    assert float(per_line.max() / c["calc_n_rot"].mean()) < 1e-9, "a speed line has more than one speed"

    poly = to_polytropic(c)
    solved = np.isfinite(poly["eff_poly"])
    stats["D7_coolprop_failed"] = int((~solved).sum())
    stats["check_isentropic_head_median_rel_diff"] = float(np.nanmedian(poly["isen_head_rel_diff"]))
    stats["check_isentropic_head_max_rel_diff"] = float(np.nanmax(poly["isen_head_rel_diff"]))
    stats["check_inlet_density_max_rel_diff"] = float(np.nanmax(poly["rho1_rel_diff"]))
    stats["eff_poly_outside_0_1"] = int(((poly["eff_poly"] <= 0) | (poly["eff_poly"] > 1))[solved].sum())
    stats["eff_poly_below_isentropic"] = int((poly["eff_poly"] < c["comp_eta_tt"])[solved].sum())
    stats["eff_poly_median"] = float(np.nanmedian(poly["eff_poly"]))
    stats["eff_isentropic_median"] = float(np.median(c["comp_eta_tt"]))
    assert stats["check_isentropic_head_median_rel_diff"] < 1e-3, (
        "CoolProp does not reproduce DATED's own isentropic head, so the states are set up wrong"
    )

    nan_to_none = lambda values: [None if math.isnan(v) else float(v) for v in values]
    records = pl.DataFrame({
        "map_id": ids,
        "source": ["dated"] * kept.height,
        "kind": ["simulated"] * kept.height,
        "machine_id": [f"dated_geom{g:02d}" for g in geom],
        "speed_rpm": speed_rpm.tolist(),
        "flow_acfm": convert.flow_m3_s_to_acfm(c["calc_m_f"] / c["in0_rho"]).tolist(),
        "head_ft_lbf_lbm": nan_to_none(convert.head_kj_kg_to_us(poly["head_poly_j_kg"] / 1000.0)),
        "eff_poly": nan_to_none(poly["eff_poly"]),
        "eff_interpolated": [False] * kept.height,
        "source_row": kept["cond_id"].to_list(),
    }, schema=common.RECORDS)
    
    below = np.isfinite(poly["eff_poly"]) & (poly["eff_poly"] < c["comp_eta_tt"])
    stats["D8_quarantined"] = int(below.sum())
    mask = pl.Series(below.tolist())
    records.filter(~mask).write_parquet(common.PROCESSED / "records_dated.parquet")
    records.filter(mask).with_columns(
        reason=pl.lit("D8 polytropic efficiency below isentropic")
    ).write_parquet(common.PROCESSED / "rejected_dated.parquet")

    (common.RESULTS / "load_dated.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<40} {value:>12,.6g}" if isinstance(value, float) else f"  {key:<40} {value:>12,}")


if __name__ == "__main__":
    main()