"""Parses transcribed NASA TP-1337 aerodynamic readings, 

deriving ACFM and ideal-gas polytropic performance metrics from stage 

pressure and temperature ratios. Standardizes speed lines by design percentages 

to prevent reading fragmentation and enforces a strict adiabatic efficiency 

checksum to guarantee transcription integrity."""

import csv
import json

import polars as pl

import common
import convert

DESIGN_RPM = 17188.7             # TP-1337, Table II
EXPECTED_READINGS = 77


def main():
    common.ensure_dirs()
    with open(common.RAW / "nasa_tp1337.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    stats = {"readings": len(rows), "N5_worst_eff_mismatch": 0.0, "single_point_lines": 0}
    assert len(rows) == EXPECTED_READINGS, f"expected {EXPECTED_READINGS} readings, found {len(rows)}"
    assert len({r["reading"] for r in rows}) == len(rows), "a reading number appears twice"

    records, per_line = [], {}
    for r in rows:
        pr, tr, eff_printed = float(r["stage_pr"]), float(r["stage_tr"]), float(r["stage_eff_ad"])

        mismatch = abs(convert.adiabatic_eff(pr, tr) - eff_printed)                  # N5
        allowed = 0.0006 / (tr - 1.0) * eff_printed + 0.004     # the ratios are printed to 3 decimals
        assert mismatch <= allowed, (
            f"stage {r['stage']} reading {r['reading']}: printed efficiency {eff_printed}, "
            f"recomputed {convert.adiabatic_eff(pr, tr):.3f}. Check the row against page {r['page']}."
        )
        stats["N5_worst_eff_mismatch"] = max(stats["N5_worst_eff_mismatch"], mismatch)

        map_id = f"nasa_tp1337_stage{r['stage']}"                                    # N1
        per_line[(map_id, r["panel_pct_speed"])] = per_line.get((map_id, r["panel_pct_speed"]), 0) + 1
        records.append({
            "map_id": map_id,
            "source": "nasa_tp1337",
            "kind": "measured",
            "machine_id": f"nasa_stage{r['stage']}",
            "speed_rpm": float(r["panel_pct_speed"]) / 100.0 * DESIGN_RPM,          # N2
            "flow_acfm": float(convert.mass_flow_to_acfm(float(r["airflow_orifice"]))),   # N3
            "head_ft_lbf_lbm": float(convert.poly_head_us(pr, tr)),                 # N4
            "eff_poly": float(convert.poly_eff(pr, tr)),                            # N4
            "eff_interpolated": False,
            "source_row": int(r["reading"]),
        })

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