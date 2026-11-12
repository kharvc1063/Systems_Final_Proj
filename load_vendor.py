"""Parses digitized Petrobras performance curves, 

standardizing polytropic head and efficiency to US units while resolving 

formatting artifacts and linearly interpolating disjoint flow grids. Mass-flow "normal" 

curves are currently excluded pending the implementation of a real-gas equation of state 

to calculate suction density."""

import csv
import json

import polars as pl

import common
import convert

# Suction states, from ccp's tests. Pressure in Pa (absolute), temperature in K, mole fractions.
N2_SUCTION = {"p": (1599.0 + 101.3) * 1000.0, "t": 40.0 + 273.15,
              "gas": {"Nitrogen": 0.96, "Oxygen": 0.04}}
NORMAL_SUCTION = {"p": 3876.0 * 1000.0, "t": 11.0 + 273.15,
                  "gas": {"Nitrogen": 0.0040, "CarbonDioxide": 0.0022, "Methane": 0.9211, "Ethane": 0.0494,
                          "Propane": 0.0171, "IsoButane": 0.0024, "n-Butane": 0.0030, "Isopentane": 0.0004,
                          "n-Pentane": 0.0003, "n-Hexane": 0.0001}}
N2_DENSITY_CCP = 3950.0 / 214.9        # kg/m3, from the vendor point in ccp's test (kg/min over m3/min)
N2_LOSSES_KW, N2_LOSSES_RPM = 110.0, 13588.0
R_UNIVERSAL = 8.314462618              # J/(mol K)
MOLAR_MASS = {"Nitrogen": 28.0134, "Oxygen": 31.9988, "CarbonDioxide": 44.0095, "Methane": 16.0425,
              "Ethane": 30.069, "Propane": 44.0956, "IsoButane": 58.1222, "n-Butane": 58.1222,
              "Isopentane": 72.1488, "n-Pentane": 72.1488, "n-Hexane": 86.1754}     # g/mol


def density(suction: dict) -> tuple[float, float]:
    """(density in kg/m3, compressibility factor Z) of the gas at suction, from CoolProp."""
    from CoolProp.CoolProp import PropsSI

    gas = suction["gas"]
    assert abs(sum(gas.values()) - 1.0) < 1e-9, "mole fractions must add up to 1"
    mixture = "HEOS::" + "&".join(f"{name}[{fraction}]" for name, fraction in gas.items())
    rho = PropsSI("D", "P", suction["p"], "T", suction["t"], mixture)
    molar_mass = sum(MOLAR_MASS[name] * fraction for name, fraction in gas.items()) / 1000.0
    rho_ideal = suction["p"] * molar_mass / (R_UNIVERSAL * suction["t"])
    return rho, rho_ideal / rho


# map_id, file stem, machine_id, flow unit, where efficiency comes from
CURVE_SETS = [
    ("vendor_lp_sec1_caso_a", "lp-sec1-caso-a", "petrobras_lp_sec1", "m3/h", "eff"),
    ("vendor_eval_lp_sec1_caso_a", "eval-lp-sec1-caso-a", "petrobras_lp_sec1", "m3/h", "eff"),
    ("vendor_p78_main_n2", "p78-main-N2", "petrobras_p78_main", "m3/min", "power_shaft"),
    ("vendor_normal", "normal", "petrobras_normal", "kg/h", "eff"),
]

def number(text: str) -> float:
    return float(text.strip().replace(",", "."))                    # V3


def read_curve(path, stats) -> dict[float, list[tuple[int, float, float]]]:
    """{speed in rpm: [(row number in the file, x, y), ...]} for one digitized file."""
    lines: dict[float, list[tuple[int, float, float]]] = {}
    speed = None
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or not row[0].strip():                       # V2
                stats["V2_blank_rows"] += 1
                continue
            if row[0].strip().lower() == "x":                       # V1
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
    rho_n2, z_n2 = density(N2_SUCTION)
    rho_normal, z_normal = density(NORMAL_SUCTION)
    stats["V6_n2_density_kg_m3"], stats["V7_normal_density_kg_m3"] = rho_n2, rho_normal
    stats["V7_normal_compressibility_z"] = z_normal
    assert abs(rho_n2 / N2_DENSITY_CCP - 1.0) < 0.005, (
        f"nitrogen density {rho_n2:.3f} kg/m3 is not the {N2_DENSITY_CCP:.3f} that ccp's vendor point implies")
    assert 0.80 < z_normal < 0.97, f"natural gas at 38.8 bar and 11 degC should have Z near 0.9, got {z_normal:.3f}"

    to_acfm = {
        "m3/h": convert.flow_m3_h_to_acfm,
        "m3/min": convert.flow_m3_min_to_acfm,
        "kg/h": lambda kg_h: convert.flow_m3_h_to_acfm(kg_h / rho_normal),           # V7
    }

    records = []
    for map_id, stem, machine_id, flow_unit, eff_from in CURVE_SETS:
        head = read_curve(common.DATA / "ccp" / f"{stem}-head.csv", stats)
        other = read_curve(common.DATA / "ccp" / f"{stem}-{eff_from}.csv", stats)
        for speed, points in head.items():
            curve = sorted((x, y) for _, x, y in other.get(speed, []))
            for row_number, flow, head_kj_per_kg in points:
                value, interpolated = interpolate(flow, curve)                      # V4, V5
                if value is not None and eff_from == "power_shaft":                 # V6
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