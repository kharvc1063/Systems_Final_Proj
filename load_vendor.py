"""Stage: Petrobras vendor curves -> processed/records_vendor.parquet.

    uv run python load_vendor.py

Reads the digitized head and efficiency (or shaft-power) curves in data/ccp/, converts them
to US units, and writes one row per head point. Head is polytropic head and efficiency is
polytropic efficiency, as ccp defines them for these files.

Rules, each one counted in results/load_vendor.json:
  V1  a row starting with "x" opens a new speed line; the number after it is the speed in rpm
  V2  blank rows are skipped
  V3  a decimal comma is read as a decimal point ("153,823" is 153.823)
  V4  efficiency was digitized at other flows than head, so it is interpolated linearly to
      each head flow and flagged eff_interpolated
  V5  a head flow outside the efficiency curve's flow range gets a null efficiency, never an
      extrapolated one
  V6  p78-main-N2 has a shaft-power curve and no efficiency curve. Efficiency is
      mass flow x head / (shaft power - mechanical losses), the way ccp computes it.
      Losses are 110 kW at 13 588 rpm (the third number in the file's first header) and
      scale with (speed / 13 588) ^ 2.5 at the other speeds. Shaft power is interpolated
      to each head flow, so these efficiencies are flagged eff_interpolated
  V7  the "normal" set gives mass flow (kg/h). ACFM is mass flow / gas density at suction

Gas densities come from the team's Peng-Robinson model (peng_robinson.py, a port of Mihir's
code), at the suction states in SUCTION, taken from ccp's own tests. Both lp-sec1 curve sets
use the lp-sec1-caso-a suction state. Two checks stop the run: the nitrogen density must be
within 1% of the value ccp's vendor point implies, and the natural gas must have a
compressibility Z between 0.80 and 0.97.
"""

import csv
import json

import polars as pl

import common
import convert
import peng_robinson

LP_GAS = dict(methane=58.976, ethane=3.099, propane=0.6, butane=0.08, ibutane=0.05, pentane=0.01,
              ipentane=0.01, n2=0.55, h2s=0.02, co2=36.605)
SUCTION = {
    "vendor_normal": (3876e3, 284.15, dict(n2=0.4, co2=0.22, methane=92.11, ethane=4.94, propane=1.71,
                                           ibutane=0.24, butane=0.3, ipentane=0.04, pentane=0.03,
                                           hexane=0.01)),
    "vendor_lp_sec1_caso_a": (4.08e5, 306.75, LP_GAS),
    "vendor_eval_lp_sec1_caso_a": (4.08e5, 306.75, LP_GAS),
    "vendor_p78_main_n2": (1599e3 + 101.3e3, 313.15, dict(n2=0.96, o2=0.04)),
}
N2_DENSITY_CCP = 3950.0 / 214.9        # kg/m3, from the vendor point in ccp's test (kg/min over m3/min)
N2_LOSSES_KW, N2_LOSSES_RPM = 110.0, 13588.0


def density(map_id: str) -> tuple[float, float]:
    """(density in kg/m3, compressibility factor Z) of the gas at suction, Peng-Robinson."""
    pressure, temperature, composition = SUCTION[map_id]
    rho, z, _ = peng_robinson.Mixture(composition).state(pressure, temperature)
    return rho, z


# map_id, file stem, machine_id, flow unit, where efficiency comes from
CURVE_SETS = [
    ("vendor_lp_sec1_caso_a", "lp-sec1-caso-a", "petrobras_lp_sec1", "m3/h", "eff"),
    ("vendor_eval_lp_sec1_caso_a", "eval-lp-sec1-caso-a", "petrobras_lp_sec1", "m3/h", "eff"),
    ("vendor_p78_main_n2", "p78-main-N2", "petrobras_p78_main", "m3/min", "power_shaft"),
    ("vendor_normal", "normal", "petrobras_normal", "kg/h", "eff"),
]

def number(text: str) -> float:
    return float(text.strip().replace(",", "."))


def read_curve(path, stats) -> dict[float, list[tuple[int, float, float]]]:
    """{speed in rpm: [(row number in the file, x, y), ...]} for one digitized file."""
    lines: dict[float, list[tuple[int, float, float]]] = {}
    speed = None
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or not row[0].strip():
                stats["V2_blank_rows"] += 1
                continue
            if row[0].strip().lower() == "x":
                speed = number(row[1])
                assert speed not in lines, f"{path.name}: speed {speed} appears twice"
                lines[speed] = []
                continue
            lines[speed].append((reader.line_num, number(row[0]), number(row[1])))
    return lines


def interpolate(x: float, curve: list[tuple[float, float]]) -> tuple[float | None, bool]:
    """(y at x, was it interpolated). curve is [(x, y), ...] sorted by x. None outside its range."""
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x == x0:
            return y0, False
        if x0 < x < x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0), True
    if curve and x == curve[-1][0]:
        return curve[-1][1], False
    return None, False


def load(stats) -> list[dict]:
    rho_n2, z_n2 = density("vendor_p78_main_n2")
    rho_normal, z_normal = density("vendor_normal")
    stats["V6_n2_density_kg_m3"], stats["V7_normal_density_kg_m3"] = rho_n2, rho_normal
    stats["V7_normal_compressibility_z"] = z_normal
    assert abs(rho_n2 / N2_DENSITY_CCP - 1.0) < 0.01, (
        f"nitrogen density {rho_n2:.3f} kg/m3 is not the {N2_DENSITY_CCP:.3f} that ccp's vendor point implies")
    assert 0.80 < z_normal < 0.97, f"natural gas at 38.8 bar and 11 degC should have Z near 0.9, got {z_normal:.3f}"

    to_acfm = {
        "m3/h": convert.flow_m3_h_to_acfm,
        "m3/min": convert.flow_m3_min_to_acfm,
        "kg/h": lambda kg_h: convert.flow_m3_h_to_acfm(kg_h / rho_normal),
    }

    records = []
    for map_id, stem, machine_id, flow_unit, eff_from in CURVE_SETS:
        head = read_curve(common.DATA / "ccp" / f"{stem}-head.csv", stats)
        other = read_curve(common.DATA / "ccp" / f"{stem}-{eff_from}.csv", stats)
        for speed, points in head.items():
            curve = sorted((x, y) for _, x, y in other.get(speed, []))
            for row_number, flow, head_kj_per_kg in points:
                value, interpolated = interpolate(flow, curve)
                if value is not None and eff_from == "power_shaft":
                    losses_kw = N2_LOSSES_KW * (speed / N2_LOSSES_RPM) ** 2.5
                    mass_flow_kg_s = flow / 60.0 * rho_n2
                    value = mass_flow_kg_s * head_kj_per_kg / (value - losses_kw)   # kJ/s over kW
                    interpolated = True
                    stats["V6_eff_from_shaft_power"] += 1
                if value is None:
                    stats["V5_eff_null"] += 1
                elif interpolated:
                    stats["V4_eff_interpolated"] += 1
                else:
                    stats["eff_at_a_digitized_flow"] += 1
                records.append({
                    "map_id": map_id,
                    "source": "petrobras_vendor",
                    "kind": "vendor",
                    "machine_id": machine_id,
                    "speed_rpm": float(speed),
                    "flow_acfm": to_acfm[flow_unit](flow),
                    "head_ft_lbf_lbm": convert.head_kj_kg_to_us(head_kj_per_kg),
                    "eff_poly": value,
                    "eff_interpolated": interpolated,
                    "source_row": row_number,
                })
        stats[f"points_{map_id}"] = sum(len(p) for p in head.values())
        stats[f"lines_{map_id}"] = len(head)

    n2_eff = [r["eff_poly"] for r in records if r["map_id"] == "vendor_p78_main_n2" and r["eff_poly"] is not None]
    stats["V6_n2_eff_min"], stats["V6_n2_eff_max"] = min(n2_eff), max(n2_eff)
    assert 0.5 < min(n2_eff) and max(n2_eff) < 0.9, "nitrogen efficiencies from shaft power are not plausible"
    return records


def main():
    common.ensure_dirs()
    stats = {"V2_blank_rows": 0, "V4_eff_interpolated": 0, "V5_eff_null": 0, "V6_eff_from_shaft_power": 0,
             "eff_at_a_digitized_flow": 0}
    records = load(stats)
    stats["records"] = len(records)
    pl.DataFrame(records, schema=common.RECORDS).write_parquet(common.PROCESSED / "records_vendor.parquet")
    (common.RESULTS / "load_vendor.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
                print(f"  {key:<40} {value:>10.4f}" if isinstance(value, float) else f"  {key:<40} {value:>10,}")


if __name__ == "__main__":
    main()