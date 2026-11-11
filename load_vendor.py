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

# map_id, file stem, machine_id, flow conversion, has an efficiency curve
CURVE_SETS = [
    ("vendor_lp_sec1_caso_a", "lp-sec1-caso-a", "petrobras_lp_sec1", convert.flow_m3_h_to_acfm, True),
    ("vendor_eval_lp_sec1_caso_a", "eval-lp-sec1-caso-a", "petrobras_lp_sec1", convert.flow_m3_h_to_acfm, True),
    ("vendor_p78_main_n2", "p78-main-N2", "petrobras_p78_main", convert.flow_m3_min_to_acfm, False),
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
    records = []
    for map_id, stem, machine_id, to_acfm, has_eff in CURVE_SETS:
        head = read_curve(common.DATA / "ccp" / f"{stem}-head.csv", stats)
        eff = read_curve(common.DATA / "ccp" / f"{stem}-eff.csv", stats) if has_eff else {}
        for speed, points in head.items():
            eff_curve = sorted((x, y) for _, x, y in eff.get(speed, []))
            for row_number, flow, head_kj_per_kg in points:
                eff_value, interpolated = interpolate(flow, eff_curve)      # V4, V5, V6
                if eff_value is None:
                    stats["V5_V6_eff_null"] += 1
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
                    "flow_acfm": to_acfm(flow),
                    "head_ft_lbf_lbm": convert.head_kj_kg_to_us(head_kj_per_kg),
                    "eff_poly": eff_value,
                    "eff_interpolated": interpolated,
                    "source_row": row_number,
                })
        stats[f"points_{map_id}"] = sum(len(p) for p in head.values())
        stats[f"lines_{map_id}"] = len(head)
    return records


def main():
    common.ensure_dirs()
    stats = {"V2_blank_rows": 0, "V4_eff_interpolated": 0, "V5_V6_eff_null": 0, "eff_at_a_digitized_flow": 0}
    records = load(stats)
    stats["records"] = len(records)
    pl.DataFrame(records, schema=common.RECORDS).write_parquet(common.PROCESSED / "records_vendor.parquet")
    (common.RESULTS / "load_vendor.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<40} {value:>6,}")


if __name__ == "__main__":
    main()