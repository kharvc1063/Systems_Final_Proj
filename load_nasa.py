"""Stage: NASA TP-1337 readings and NASA Rotor 37 -> processed/records_nasa.parquet.

    uv run python load_nasa.py

Reads raw/nasa_tp1337.csv, the hand transcription of Tables III to VI of NASA TP-1337
(Reid and Moore, 1978): stages 35, 36, 37 and 38, air, one row per reading, 77 readings.
The values are the report's own, in its own units (airflow in kg/sec, speed in rpm).

Rules, each one counted in results/load_nasa.json:
  N1  two maps per stage. The stage map (nasa_tp1337_stage35) uses the stage values, rotor plus
      stator. The rotor map (nasa_tp1337_stage35_rotor) uses the rotor-only values. Both come
      from the same readings, so they share the stage's machine_id
  N2  a speed line is one table panel (100, 90, ... percent of design speed). Its speed is that
      percentage of the design speed, 17 188.7 rpm
  N3  flow in ACFM is the airflow at the orifice at standard inlet conditions (288.15 K, 101 325 Pa)
  N4  polytropic efficiency and head come from the pressure and temperature ratios,
      ideal gas, gamma 1.4, inlet at 288.15 K
  N5  check: the adiabatic efficiency recomputed from the two ratios must match the printed
      one, within the rounding of ratios printed to 3 decimals. A reading that does not
      match stops the run, because it means a typing mistake
  N6  each reading was taken a few rpm off its panel's speed. The fan laws move it onto the
      nominal line: flow x (nominal / measured rpm), head x (nominal / measured rpm)^2,
      efficiency unchanged. The largest correction is counted

Also reads raw/nasa_rotor37.csv: Rotor 37 alone (no stator), the 13 measured points of its
100 percent speed line, from NASA's rotor37-exp data as converted in the team's
real_axial_nasa.csv.
  R1  one map, nasa_rotor37, one speed line at 100 percent of 17 188.7 rpm, same N3 and N4
  R2  the data gives no temperature ratio. It is worked back from the pressure ratio and
      the adiabatic efficiency, ideal gas, gamma 1.4
  R3  machine_id is nasa_stage37, because Rotor 37 is the rotor of Stage 37. Splits are made
      inside one map, so this does not affect them. It matters when methods are compared
      across compressors: maps that share a machine_id are not independent
"""

import csv
import json

import polars as pl

import common
import convert

DESIGN_RPM = 17188.7             # TP-1337, Table II
EXPECTED_READINGS = 77
EXPECTED_ROTOR37_POINTS = 13


def main():
    common.ensure_dirs()
    with open(common.RAW / "nasa_tp1337.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    stats = {"readings": len(rows), "N5_worst_eff_mismatch": 0.0, "N6_largest_speed_correction": 0.0,
             "single_point_lines": 0}
    assert len(rows) == EXPECTED_READINGS, f"expected {EXPECTED_READINGS} readings, found {len(rows)}"
    assert len({r["reading"] for r in rows}) == len(rows), "a reading number appears twice"

    records, per_line = [], {}
    for r in rows:
        for part in ("stage", "rotor"):
            pr, tr = float(r[f"{part}_pr"]), float(r[f"{part}_tr"])
            eff_printed = float(r[f"{part}_eff_ad"])

            mismatch = abs(convert.adiabatic_eff(pr, tr) - eff_printed)
            allowed = 0.0006 / (tr - 1.0) * eff_printed + 0.004     # the ratios are printed to 3 decimals
            assert mismatch <= allowed, (
                f"stage {r['stage']} reading {r['reading']}: printed {part} efficiency {eff_printed}, "
                f"recomputed {convert.adiabatic_eff(pr, tr):.3f}. Check the row against page {r['page']}."
            )
            stats["N5_worst_eff_mismatch"] = max(stats["N5_worst_eff_mismatch"], mismatch)

            nominal_rpm = float(r["panel_pct_speed"]) / 100.0 * DESIGN_RPM
            factor = nominal_rpm / float(r["speed_rpm"])
            stats["N6_largest_speed_correction"] = max(stats["N6_largest_speed_correction"], abs(factor - 1.0))

            map_id = f"nasa_tp1337_stage{r['stage']}" + ("_rotor" if part == "rotor" else "")
            per_line[(map_id, r["panel_pct_speed"])] = per_line.get((map_id, r["panel_pct_speed"]), 0) + 1
            records.append({
                "map_id": map_id,
                "source": "nasa_tp1337",
                "kind": "measured",
                "machine_id": f"nasa_stage{r['stage']}",
                "speed_rpm": nominal_rpm,
                "flow_acfm": float(convert.mass_flow_to_acfm(float(r["airflow_orifice"]))) * factor,
                "head_ft_lbf_lbm": float(convert.poly_head_us(pr, tr)) * factor**2,
                "eff_poly": float(convert.poly_eff(pr, tr)),
                "eff_interpolated": False,
                "source_row": int(r["reading"]),
            })

    with open(common.RAW / "nasa_rotor37.csv", newline="") as f:
        rotor37 = list(csv.DictReader(f))

    assert len(rotor37) == EXPECTED_ROTOR37_POINTS, f"expected {EXPECTED_ROTOR37_POINTS} Rotor 37 points"
    exponent = (convert.GAMMA_AIR - 1.0) / convert.GAMMA_AIR
    
    for number, r in enumerate(rotor37, start=1):
        pr, eff_ad = float(r["rotor_pr"]), float(r["rotor_eff_ad"])
        tr = 1.0 + (pr ** exponent - 1.0) / eff_ad
        per_line[("nasa_rotor37", r["pct_design_speed"])] = per_line.get(("nasa_rotor37", r["pct_design_speed"]), 0) + 1
        records.append({
            "map_id": "nasa_rotor37",
            "source": "nasa_rotor37",
            "kind": "measured",
            "machine_id": "nasa_stage37",
            "speed_rpm": float(r["pct_design_speed"]) / 100.0 * DESIGN_RPM,
            "flow_acfm": float(convert.mass_flow_to_acfm(float(r["flow_kg_s"]))),
            "head_ft_lbf_lbm": float(convert.poly_head_us(pr, tr)),
            "eff_poly": float(convert.poly_eff(pr, tr)),
            "eff_interpolated": False,
            "source_row": number,
        })
    
    stats["rotor37_points"] = len(rotor37)
    stats["maps"] = len({rec["map_id"] for rec in records})
    stats["lines"] = len(per_line)
    stats["single_point_lines"] = sum(1 for n in per_line.values() if n == 1)
    stats["eff_poly_min"] = min(rec["eff_poly"] for rec in records)
    stats["eff_poly_max"] = max(rec["eff_poly"] for rec in records)

    pl.DataFrame(records, schema=common.RECORDS).write_parquet(common.PROCESSED / "records_nasa.parquet")
    (common.RESULTS / "load_nasa.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<40} {value:>10.4f}" if isinstance(value, float) else f"  {key:<40} {value:>10,}")


if __name__ == "__main__":
    main()