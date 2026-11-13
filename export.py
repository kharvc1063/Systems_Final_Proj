"""Stage: the team's CSV files. The contract tables -> the files Mihir's code reads.

Regression Studio, the benchmark and the Greitzer code (repo compressor-map-dataset) read
CSV files with their own column names, map names and source names. This stage writes those
files from the contract tables, so that code runs unchanged on this pipeline's data:

  processed/all_maps_long.csv          vendor, DATED and NCP01 maps, one row per point
  processed/real_maps_long.csv         NASA tests and steady field data, same layout plus line_id
  processed/real_axial_nasa.csv        NASA readings, one row per reading and part
  processed/field_petrobras_utgca.csv  every field record, with the steady flag

Nothing is cleaned or decided here. Every head, flow, speed and efficiency is copied from
points.parquet or field.parquet. The stage only renames, and adds the columns the Greitzer
code needs for its pressure-ratio maps (mass flow, pressure ratio, ideal-gas k, Z R T / M),
worked out the way build_datasets.py and build_field_data.py do it:

  X1  vendor: suction density, Z and k from the Peng-Robinson model at the suction state in
      load_vendor.py. Pressure ratio from PR = (1 + Hp / (m ZRT/M)) ^ m, m = eff k / (k - 1).
      A point without efficiency borrows the nearest one on its line for this formula only
  X2  DATED: mass flow, pressure ratio and inlet state are read back from the DATED file by
      row number (cond_id). Z R T / M is the inlet P / rho, which is exact
  X3  NCP01: speed is written as percent of design corrected speed ("% Nc"), not rpm
  X4  NASA: pressure ratio from the transcription, air at standard inlet conditions
  X5  field data goes into real_maps_long.csv as steady records only, in five speed bands
      per unit (line_id 0 to 4), because it has no speed lines
"""
import csv
import json

import numpy as np
import polars as pl

import common
import convert
import load_field
import load_ncp01
import load_vendor
import peng_robinson

KG_S_TO_LBM_MIN = 60.0 / 0.45359237
ZRT_M_AIR = convert.R_AIR * convert.T_STD / convert.J_KG_PER_FT_LBF_LBM       # ft.lbf/lbm
RHO_AIR = convert.P_STD / (convert.R_AIR * convert.T_STD)                      # kg/m3

# this pipeline's names -> the names Mihir's code looks for
SOURCE_NAME = {"petrobras_vendor": "ccp_petrobras", "dated": "dated_zenodo", "ncp01": "pycycle_nasa",
               "nasa_tp1337": "nasa_tp1337", "nasa_rotor37": "nasa_rotor37_suder"}
VENDOR_MAP = {
    "vendor_normal": ("ccp_normal_NG", "natural gas (92% CH4)"),
    "vendor_lp_sec1_caso_a": ("ccp_lp_sec1_caso_a", "CO2-rich gas (59% CH4, 37% CO2)"),
    "vendor_eval_lp_sec1_caso_a": ("ccp_lp_sec1_caso_a_eval", "CO2-rich gas (59% CH4, 37% CO2)"),
    "vendor_p78_main_n2": ("ccp_p78_main_N2", "N2 96% / O2 4%"),
}
# ideal-gas cp/cv near 300 K for the DATED fluids, as in build_datasets.py
K_FLUID = {"air": 1.400, "ammonia": 1.304, "propane": 1.127, "isobutane": 1.094, "pentane": 1.074,
           "r134a": 1.106, "r1234yf": 1.089, "r245fa": 1.074}
DATED_COLUMNS = ["cond_id", "geom_id", "fluid", "in_T", "in_P", "in0_rho", "calc_m_f", "calc_tip_speed",
                 "comp_pr", "comp_eta_tt", "comp_flow", "comp_head"]

MAPS_LONG = ["source", "map_id", "fluid", "speed_rpm", "speed_rel", "flow_native", "flow_native_units",
             "flow_acfm", "mass_lbm_min", "head_native", "head_native_units", "head_ftlbf_lbm", "head_type",
             "efficiency", "eff_type", "head_is_ftlbf_lbm", "eff_isentropic", "pressure_ratio", "k_ideal",
             "zrt_m_ftlbf_lbm", "surge_flag", "speed", "speed_units", "hnn"]
REAL_LONG = ["source", "map_id", "fluid", "speed_rpm", "speed_rel", "flow_acfm", "mass_lbm_min",
             "head_ftlbf_lbm", "efficiency", "pressure_ratio", "k_ideal", "zrt_m_ftlbf_lbm", "line_id",
             "speed", "speed_units", "hnn", "head_type", "surge_flag"]
NASA_READINGS = ["source", "map_id", "machine", "reading", "speed_rpm", "speed_pct", "mass_lbm_min", "acfm",
                 "pressure_ratio", "temp_ratio", "eff_isentropic", "head_poly_ftlbf_lbm", "eff_poly",
                 "head_is_ftlbf_lbm", "hnn"]
FIELD_LONG = ["source", "map_id", "machine", "unit", "timestamp", "speed_rpm", "ps_kpa", "ts_c", "pd_kpa",
              "td_c", "flow_m3h", "acfm", "mass_lbm_min", "pressure_ratio", "z_suction", "mw",
              "head_poly_ftlbf_lbm", "head_poly_kjkg", "eff_poly", "k_ideal", "zrt_m_ftlbf_lbm", "hnn", "steady"]


def write_csv(path, columns: list[str], rows: list[dict]) -> None:
    """An empty cell for None, the way pandas reads a missing value."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            assert set(row) == set(columns), f"{path.name}: {sorted(set(row) ^ set(columns))}"
            writer.writerow(["" if row[c] is None else row[c] for c in columns])


def by_line(points: list[dict]) -> dict[str, list[dict]]:
    lines: dict[str, list[dict]] = {}
    for p in points:
        lines.setdefault(p["line_id"], []).append(p)
    for line in lines.values():
        line.sort(key=lambda p: p["flow_acfm"])
    return lines


def top_speed(points: list[dict]) -> dict[str, float]:
    top: dict[str, float] = {}
    for p in points:
        top[p["map_id"]] = max(top.get(p["map_id"], 0.0), p["speed_rpm"])
    return top


def poly_to_isentropic(head, eff, k, zrt_m):
    """(isentropic head, isentropic efficiency, pressure ratio) from polytropic head and
    efficiency, ideal-gas exponent k and suction Z R T / M. Head and zrt_m in the same unit."""
    m = eff * k / (k - 1.0)
    pr = (1.0 + head / (zrt_m * m)) ** m
    head_is = zrt_m * k / (k - 1.0) * (pr ** ((k - 1.0) / k) - 1.0)
    return head_is, head_is / (head / eff), pr


# -- all_maps_long.csv --------------------------------------------------------------------------

def vendor_rows(points: list[dict]) -> list[dict]:                                        # X1
    flow_unit = {map_id: unit for map_id, _, _, unit, _ in load_vendor.CURVE_SETS}
    top = top_speed(points)
    rows = []
    for line in by_line(points).values():
        map_id = line[0]["map_id"]
        his_id, fluid = VENDOR_MAP[map_id]
        pressure, temperature, composition = load_vendor.SUCTION[map_id]
        mixture = peng_robinson.Mixture(composition)
        rho, z, _ = mixture.state(pressure, temperature)
        k = mixture.k_ideal(300.0)
        zrt_m = z * peng_robinson.R * temperature / mixture.molar_mass / convert.J_KG_PER_FT_LBF_LBM
        known = [(p["flow_acfm"], p["eff_poly"]) for p in line if p["eff_poly"] is not None]
        from_power = map_id == "vendor_p78_main_n2"
        for i, p in enumerate(line):
            eff = p["eff_poly"]
            eff_for_pr = eff if eff is not None else (
                float(np.interp(p["flow_acfm"], [q for q, _ in known], [e for _, e in known])) if known else 0.8)
            head_is, eff_is, pr = poly_to_isentropic(p["head_ft_lbf_lbm"], eff_for_pr, k, zrt_m)
            m3_s = p["flow_acfm"] / convert.CFM_PER_M3_S
            native = {"m3/h": m3_s * 3600.0, "m3/min": m3_s * 60.0, "kg/h": m3_s * 3600.0 * rho}[flow_unit[map_id]]
            rows.append({
                "source": "ccp_petrobras", "map_id": his_id, "fluid": fluid,
                "speed_rpm": p["speed_rpm"], "speed_rel": p["speed_rpm"] / top[map_id],
                "flow_native": native, "flow_native_units": flow_unit[map_id],
                "flow_acfm": p["flow_acfm"], "mass_lbm_min": m3_s * rho * KG_S_TO_LBM_MIN,
                "head_native": p["head_ft_lbf_lbm"] * convert.J_KG_PER_FT_LBF_LBM / 1000.0,
                "head_native_units": "kJ/kg polytropic",
                "head_ftlbf_lbm": p["head_ft_lbf_lbm"], "head_type": "polytropic (vendor)",
                "efficiency": eff,
                "eff_type": ("polytropic (m*Hp/(shaft power - mech. losses))" if from_power
                             else "polytropic (vendor curve)"),
                "head_is_ftlbf_lbm": head_is, "eff_isentropic": eff_is if eff is not None else None,
                "pressure_ratio": pr, "k_ideal": k, "zrt_m_ftlbf_lbm": zrt_m,
                "surge_flag": int(i == 0), "speed": p["speed_rpm"], "speed_units": "rpm", "hnn": p["hnn"],
            })
    return rows


def dated_rows(points: list[dict]) -> list[dict]:                                         # X2
    wanted = {p["source_row"] for p in points}
    assert len(wanted) == len(points), "two DATED points share a row number (cond_id)"
    raw = {}
    for row in pl.read_parquet(common.DATA / "dated" / "dated_real_map.parquet", columns=DATED_COLUMNS).to_dicts():
        if row["cond_id"] in wanted:
            assert row["cond_id"] not in raw, "cond_id is not unique in the DATED file"
            raw[row["cond_id"]] = row
    assert len(raw) == len(points), "some DATED points were not found again in the DATED file"

    top = top_speed(points)
    names: dict[str, str] = {}
    rows = []
    for line in by_line(points).values():
        for i, p in enumerate(line):
            r = raw[p["source_row"]]
            his_id = f"dated_g{r['geom_id']:02d}_{r['fluid']}_T{r['in_T']:.0f}_P{r['in_P'] / 1e3:.0f}k"
            assert names.setdefault(p["map_id"], his_id) == his_id, f"{p['map_id']} maps to two names"
            rows.append({
                "source": "dated_zenodo", "map_id": his_id,
                "fluid": f"{r['fluid']} | geometry {r['geom_id']:02d}",
                "speed_rpm": p["speed_rpm"], "speed_rel": p["speed_rpm"] / top[p["map_id"]],
                "flow_native": r["comp_flow"], "flow_native_units": "phi = V_in/(U2 r2^2)",
                "flow_acfm": p["flow_acfm"], "mass_lbm_min": r["calc_m_f"] * KG_S_TO_LBM_MIN,
                "head_native": r["comp_head"], "head_native_units": "psi = dh0s/U2^2",
                "head_ftlbf_lbm": p["head_ft_lbf_lbm"],
                "head_type": "polytropic (CoolProp real-gas conversion of isentropic)",
                "efficiency": p["eff_poly"],
                "eff_type": "polytropic (CoolProp real-gas conversion of isentropic t-t)",
                "head_is_ftlbf_lbm": r["comp_head"] * r["calc_tip_speed"] ** 2 / convert.J_KG_PER_FT_LBF_LBM,
                "eff_isentropic": r["comp_eta_tt"], "pressure_ratio": r["comp_pr"],
                "k_ideal": K_FLUID[r["fluid"]],
                "zrt_m_ftlbf_lbm": r["in_P"] / r["in0_rho"] / convert.J_KG_PER_FT_LBF_LBM,
                "surge_flag": int(i == 0), "speed": p["speed_rpm"], "speed_units": "rpm", "hnn": p["hnn"],
            })
    assert len(set(names.values())) == len(names), "two DATED maps got the same name"
    return rows


def ncp01_rows(points: list[dict]) -> list[dict]:                                         # X3
    arrays = load_ncp01.read_arrays(common.DATA / "pycycle" / "ncp01.py.txt")
    n_rlines = len(arrays["RlineMap"])
    rows = []
    for line in by_line(points).values():
        for i, p in enumerate(line):
            s, j = divmod(p["source_row"], n_rlines)
            flow_lbm_s, pr, eff_ad = arrays["WcMap"][0][s][j], arrays["PRmap"][0][s][j], arrays["effMap"][0][s][j]
            percent = p["speed_rpm"] / load_ncp01.NOMINAL_DESIGN_RPM * 100.0
            k = convert.GAMMA_AIR
            rows.append({
                "source": "pycycle_nasa", "map_id": "npss_ncp01", "fluid": "air (std day)",
                "speed_rpm": None, "speed_rel": percent / 100.0,
                "flow_native": flow_lbm_s, "flow_native_units": "Wc lbm/s (unscaled map)",
                "flow_acfm": p["flow_acfm"], "mass_lbm_min": flow_lbm_s * 60.0,
                "head_native": pr, "head_native_units": "pressure ratio",
                "head_ftlbf_lbm": p["head_ft_lbf_lbm"],
                "head_type": "polytropic, derived from PR + adiabatic eff (air, std day)",
                "efficiency": p["eff_poly"], "eff_type": "polytropic (from map adiabatic eff)",
                "head_is_ftlbf_lbm": ZRT_M_AIR * k / (k - 1.0) * (pr ** ((k - 1.0) / k) - 1.0),
                "eff_isentropic": eff_ad, "pressure_ratio": pr, "k_ideal": k, "zrt_m_ftlbf_lbm": ZRT_M_AIR,
                "surge_flag": int(i == 0), "speed": percent, "speed_units": "% Nc",
                "hnn": p["head_ft_lbf_lbm"] / percent**2,
            })
    return rows


# -- the measured data --------------------------------------------------------------------------

def nasa_lookup() -> dict:
    """{(his map name, reading or row number): the transcribed row plus its ratios}"""
    out = {}
    with open(common.RAW / "nasa_tp1337.csv", newline="") as f:
        for r in csv.DictReader(f):
            for part in ("stage", "rotor"):
                out[(f"nasa_{part}{r['stage']}", int(r["reading"]))] = {
                    "pr": float(r[f"{part}_pr"]), "tr": float(r[f"{part}_tr"]), "eff_ad": float(r[f"{part}_eff_ad"]),
                    "rpm": float(r["speed_rpm"]), "pct": float(r["pct_design_speed"]),
                    "kg_s": float(r["airflow_orifice"])}
    exponent = (convert.GAMMA_AIR - 1.0) / convert.GAMMA_AIR
    with open(common.RAW / "nasa_rotor37.csv", newline="") as f:
        for number, r in enumerate(csv.DictReader(f), start=1):
            pr, eff_ad = float(r["rotor_pr"]), float(r["rotor_eff_ad"])
            pct = float(r["pct_design_speed"])
            out[("nasa_rotor37_suder", number)] = {
                "pr": pr, "tr": 1.0 + (pr**exponent - 1.0) / eff_ad, "eff_ad": eff_ad,
                "rpm": pct / 100.0 * 17188.7, "pct": pct, "kg_s": float(r["flow_kg_s"])}
    return out


def nasa_name(map_id: str) -> str:
    """nasa_tp1337_stage35_rotor -> nasa_rotor35, nasa_tp1337_stage35 -> nasa_stage35"""
    if map_id == "nasa_rotor37":
        return "nasa_rotor37_suder"
    stage = map_id.removeprefix("nasa_tp1337_stage").removesuffix("_rotor")
    return f"nasa_rotor{stage}" if map_id.endswith("_rotor") else f"nasa_stage{stage}"


def nasa_rows(points: list[dict], source_of: dict) -> tuple[list[dict], list[dict]]:      # X4
    """(rows for real_maps_long.csv, rows for real_axial_nasa.csv)"""
    lookup = nasa_lookup()
    k = convert.GAMMA_AIR
    top = top_speed(points)
    long_rows, reading_rows = [], []
    for line in by_line(points).values():
        for i, p in enumerate(line):
            his_id = nasa_name(p["map_id"])
            raw = lookup[(his_id, p["source_row"])]
            m3_s = p["flow_acfm"] / convert.CFM_PER_M3_S
            percent = round(p["speed_rpm"] / 17188.7 * 100.0, 6)
            long_rows.append({
                "source": SOURCE_NAME[source_of[p["map_id"]]], "map_id": his_id, "fluid": "air (std day)",
                "speed_rpm": p["speed_rpm"], "speed_rel": p["speed_rpm"] / top[p["map_id"]],
                "flow_acfm": p["flow_acfm"], "mass_lbm_min": m3_s * RHO_AIR * KG_S_TO_LBM_MIN,
                "head_ftlbf_lbm": p["head_ft_lbf_lbm"], "efficiency": p["eff_poly"],
                "pressure_ratio": raw["pr"], "k_ideal": k, "zrt_m_ftlbf_lbm": ZRT_M_AIR,
                "line_id": percent, "speed": p["speed_rpm"], "speed_units": "rpm", "hnn": p["hnn"],
                "head_type": "polytropic", "surge_flag": int(i == 0),
            })

            head_as_read = float(convert.poly_head_us(raw["pr"], raw["tr"]))

            reading_rows.append({
                "source": SOURCE_NAME[source_of[p["map_id"]]], "map_id": his_id, "machine": "axial",
                "reading": p["source_row"], "speed_rpm": raw["rpm"], "speed_pct": raw["pct"],
                "mass_lbm_min": raw["kg_s"] * KG_S_TO_LBM_MIN,
                "acfm": raw["kg_s"] / RHO_AIR * convert.CFM_PER_M3_S,
                "pressure_ratio": raw["pr"], "temp_ratio": raw["tr"], "eff_isentropic": raw["eff_ad"],
                "head_poly_ftlbf_lbm": head_as_read, "eff_poly": p["eff_poly"],
                "head_is_ftlbf_lbm": ZRT_M_AIR * k / (k - 1.0) * (raw["pr"] ** ((k - 1.0) / k) - 1.0),
                "hnn": head_as_read / raw["rpm"] ** 2,
            })
    return long_rows, reading_rows


def speed_bands(speeds: list[float], n: int = 5) -> list[int]:
    """Band 0 to n-1 by speed quantile, the same bands pandas.qcut gives."""
    edges = np.unique(np.quantile(speeds, np.linspace(0.0, 1.0, n + 1)))
    return [max(int(np.searchsorted(edges, s, side="left")) - 1, 0) for s in speeds]


def field_rows(field: list[dict]) -> tuple[list[dict], list[dict]]:                       # X5
    """(rows for real_maps_long.csv, rows for field_petrobras_utgca.csv)"""
    every = [{
        "source": "petrobras_field", "map_id": f"utgca_unit_{r['unit']}", "machine": "centrifugal",
        "unit": r["unit"], "timestamp": r["timestamp"], "speed_rpm": r["speed_rpm"],
        "ps_kpa": r["ps_kpa"], "ts_c": r["ts_c"], "pd_kpa": r["pd_kpa"], "td_c": r["td_c"],
        "flow_m3h": r["flow_m3h"], "acfm": r["flow_acfm"], "mass_lbm_min": r["mass_lbm_min"],
        "pressure_ratio": r["pressure_ratio"], "z_suction": r["z_suction"], "mw": r["molar_mass"],
        "head_poly_ftlbf_lbm": r["head_ft_lbf_lbm"],
        "head_poly_kjkg": r["head_ft_lbf_lbm"] * convert.J_KG_PER_FT_LBF_LBM / 1000.0,
        "eff_poly": r["eff_poly"], "k_ideal": r["k_ideal"], "zrt_m_ftlbf_lbm": r["zrt_m_ft_lbf_lbm"],
        "hnn": r["hnn"], "steady": r["steady"],
    } for r in field]

    long_rows = []
    for unit in sorted({r["unit"] for r in field}):
        steady = [r for r in field if r["unit"] == unit and r["steady"]]
        fastest = max(r["speed_rpm"] for r in steady)
        for r, band in zip(steady, speed_bands([r["speed_rpm"] for r in steady])):
            long_rows.append({
                "source": "petrobras_field", "map_id": f"utgca_unit_{unit}",
                "fluid": f"natural gas, MW {r['molar_mass']:.1f}",
                "speed_rpm": r["speed_rpm"], "speed_rel": r["speed_rpm"] / fastest,
                "flow_acfm": r["flow_acfm"], "mass_lbm_min": r["mass_lbm_min"],
                "head_ftlbf_lbm": r["head_ft_lbf_lbm"], "efficiency": r["eff_poly"],
                "pressure_ratio": r["pressure_ratio"], "k_ideal": r["k_ideal"],
                "zrt_m_ftlbf_lbm": r["zrt_m_ft_lbf_lbm"], "line_id": band,
                "speed": r["speed_rpm"], "speed_units": "rpm", "hnn": r["hnn"],
                "head_type": "polytropic", "surge_flag": 0,
            })
    return long_rows, every


def main():
    common.ensure_dirs()
    maps = pl.read_parquet(common.MAPS_FILE).to_dicts()
    points = pl.read_parquet(common.POINTS_FILE).to_dicts()
    field = pl.read_parquet(load_field.FIELD_FILE).to_dicts()
    source_of = {m["map_id"]: m["source"] for m in maps}
    of = lambda *sources: [p for p in points if source_of[p["map_id"]] in sources]

    maps_long = vendor_rows(of("petrobras_vendor")) + dated_rows(of("dated")) + ncp01_rows(of("ncp01"))
    nasa_long, nasa_readings = nasa_rows(of("nasa_tp1337", "nasa_rotor37"), source_of)
    field_long, field_every = field_rows(field)
    real_long = nasa_long + field_long
    assert len(maps_long) + len(nasa_long) == len(points), "every point must be exported exactly once"

    write_csv(common.PROCESSED / "all_maps_long.csv", MAPS_LONG, maps_long)
    write_csv(common.PROCESSED / "real_maps_long.csv", REAL_LONG, real_long)
    write_csv(common.PROCESSED / "real_axial_nasa.csv", NASA_READINGS, nasa_readings)
    write_csv(common.PROCESSED / "field_petrobras_utgca.csv", FIELD_LONG, field_every)

    count = lambda rows: len({r["map_id"] for r in rows})
    stats = {
        "all_maps_long_rows": len(maps_long), "all_maps_long_maps": count(maps_long),
        "real_maps_long_rows": len(real_long), "real_maps_long_maps": count(real_long),
        "real_axial_nasa_rows": len(nasa_readings),
        "field_rows": len(field_every), "field_steady_rows": len(field_long),
        "maps_in_both_files": count(maps_long) + count(real_long),
    }
    (common.RESULTS / "export.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<32} {value:>8,}")


if __name__ == "__main__":
    main()
