"""Stage: NASA NCP01 map from pyCycle -> processed/records_ncp01.parquet.

    uv run python load_ncp01.py

Reads data/pycycle/ncp01.py.txt, pyCycle's copy of the NPSS map ncp01 (Apache-2.0). It is a
simulated map on a grid: 11 corrected speeds (50 to 115% of design) by 12 R-lines, with
corrected flow (lbm/s), pressure ratio and adiabatic efficiency at each grid point.

The file is Python, but it is never run: it imports pyCycle, and a downloaded file should not
be executed. The loader reads its numbers with ast.literal_eval instead.

Rules, each one counted in results/load_ncp01.json:
  P1  the map has a vane-angle axis with two identical slices (0 and 90 degrees). The first
      is used, and the loader checks that the two match
  P2  one speed line per corrected speed, one point per R-line
  P3  on the choke side, several R-lines repeat the same corrected flow: the map is choked
      and the extra grid points carry no new flow. A point is kept only if its flow is higher
      than the previous R-line's on the same line. 132 grid points -> 100
  P4  corrected flow is flow at standard inlet conditions (288.15 K, 101 325 Pa), so ACFM is
      worked out at those conditions, as for NASA TP-1337
  P5  the map gives no temperature ratio. It is worked back from the pressure ratio and the
      adiabatic efficiency, ideal gas, gamma 1.4. Polytropic head and efficiency follow
  P6  the map is unscaled: its speeds are fractions of design corrected speed, not rpm. They
      are multiplied by NOMINAL_DESIGN_RPM so the column keeps its unit. That number is a
      scale, not a real machine speed. Fits with standardized inputs do not depend on it, but
      NCP01 speeds must never be quoted as real rpm
  P7  a few kept points near choke at low speed have very low efficiency (down to 0.038).
      They are what the map says, and they are kept
"""
import ast
import json

import polars as pl

import common
import convert

NOMINAL_DESIGN_RPM = 10000.0      # P6: a scale for an unscaled map, not a measured speed
LB_TO_KG = 0.45359237
EXPECTED_POINTS = 100             # the count in the proposal


def read_arrays(path) -> dict:
    """{name: nested list} for every 'NCP01.<name> = np.array(...)' line, read without running the file."""
    arrays = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute)
                and isinstance(node.value, ast.Call) and node.value.args
                and getattr(node.value.func, "attr", None) == "array"):
            arrays[node.targets[0].attr] = ast.literal_eval(node.value.args[0])
    return arrays


def main():
    common.ensure_dirs()
    arrays = read_arrays(common.DATA / "pycycle" / "ncp01.py.txt")
    speeds, rlines = arrays["NcMap"], arrays["RlineMap"]
    flow, eff, pr = arrays["WcMap"], arrays["effMap"], arrays["PRmap"]

    for name, grid in (("WcMap", flow), ("effMap", eff), ("PRmap", pr)):              # P1
        assert len(grid) == 2 and grid[0] == grid[1], f"{name}: the two vane-angle slices differ"
        assert len(grid[0]) == len(speeds) and all(len(row) == len(rlines) for row in grid[0])
    flow, eff, pr = flow[0], eff[0], pr[0]

    stats = {"grid_points": len(speeds) * len(rlines), "P3_choked_repeats_dropped": 0}
    exponent = (convert.GAMMA_AIR - 1.0) / convert.GAMMA_AIR
    records = []
    for i, speed in enumerate(speeds):                                               # P2
        for j, _ in enumerate(rlines):
            if j > 0 and flow[i][j] <= flow[i][j - 1]:                               # P3
                stats["P3_choked_repeats_dropped"] += 1
                continue
            tr = 1.0 + (pr[i][j] ** exponent - 1.0) / eff[i][j]                      # P5
            records.append({
                "map_id": "ncp01",
                "source": "ncp01",
                "kind": "simulated",
                "machine_id": "nasa_ncp01",
                "speed_rpm": speed * NOMINAL_DESIGN_RPM,                             # P6
                "flow_acfm": float(convert.mass_flow_to_acfm(flow[i][j] * LB_TO_KG)),   # P4
                "head_ft_lbf_lbm": float(convert.poly_head_us(pr[i][j], tr)),
                "eff_poly": float(convert.poly_eff(pr[i][j], tr)),
                "eff_interpolated": False,
                "source_row": i * len(rlines) + j,       # position in the grid, speed-major
            })

    assert len(records) == EXPECTED_POINTS, f"expected {EXPECTED_POINTS} points, got {len(records)}"
    stats["points"] = len(records)
    stats["lines"] = len({r["speed_rpm"] for r in records})
    stats["P7_lowest_eff_poly"] = min(r["eff_poly"] for r in records)
    stats["eff_poly_max"] = max(r["eff_poly"] for r in records)

    pl.DataFrame(records, schema=common.RECORDS).write_parquet(common.PROCESSED / "records_ncp01.parquet")
    (common.RESULTS / "load_ncp01.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<40} {value:>10.4f}" if isinstance(value, float) else f"  {key:<40} {value:>10,}")


if __name__ == "__main__":
    main()
