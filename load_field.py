"""Stage: Petrobras UTGCA field data -> processed/field.parquet.

Reads data/ccp/UTGCA_1231_12h_2019-01-01_2020-12-11.csv: the plant historian of five
centrifugal units (A to E), 12-hour values from January 2019 to December 2020, with a gas
chromatograph. This is a port of Mihir's build_field_data.py, so the numbers match his.

Field data is a time series of operating points, not a map with speed lines, so it gets its
own table and never enters maps, lines or points.

Rules, each one counted in results/load_field.json:
  F1  the tag units are not documented. Assumed: pressure in kPa absolute, temperature in
      degC, flow in actual m3/h at suction, speed in rpm
  F2  a record needs a number in all six tags of its unit and in all ten gas components.
      The historian writes text such as "Configure", "Comm Fail" and "Bad" where it has no
      value, and those records are dropped
  F3  physics screening: speed of at least 3,000 rpm, flow and suction pressure above zero,
      discharge pressure more than 5% above suction, discharge more than 5 degC above suction
  F4  polytropic head and efficiency from the suction and discharge states, with the
      Peng-Robinson gas model and the composition measured at that time stamp
  F5  efficiency must lie between 0.4 and 1.0, or the record is dropped
  F6  steady flag, per unit: flow / speed within 0.6 to 1.4 times the unit's median, and both
      head / speed^2 and efficiency within 3 robust standard deviations of the unit's median.
      It marks start-ups and recycle periods. Unsteady records stay in the table, flagged
  F7  time split from the proposal: train to 30 June 2020, test from 1 July 2020
"""
import csv
import json
import statistics

import polars as pl

import common
import convert
import peng_robinson

FIELD_FILE = common.PROCESSED / "field.parquet"
SOURCE_FILE = common.DATA / "ccp" / "UTGCA_1231_12h_2019-01-01_2020-12-11.csv"
TAG_PREFIX = "UTGCA_1231_"
TEST_FROM = "2020-07-01"                                                    # F7
KG_S_TO_LBM_MIN = 60.0 / 0.45359237
EXPECTED = {"records": 1450, "steady": 1285}      # the counts in the proposal

# unit: (suction temperature, suction pressure, discharge temperature, discharge pressure, flow, speed)
UNIT_TAGS = {
    "A": ("TIT_218_A", "PIT_203_A", "TIT_202_A", "PIT_204_A", "FIT_201_A", "SE_02_S_A"),
    "B": ("TIT_219_B", "PIT_207_B", "TIT_205_B", "PIT_208_B", "FIT_203_B", "SE_02_S_B"),
    "C": ("TIT_220_C", "PIT_230_C", "TIT_208_C", "PIT_212_C", "FIT_205_C", "SE_02_S_C"),
    "D": ("TIT_221_D", "PIT_224_D", "TIT_213_D", "PIT_225_D", "FIT_215_D", "SE_02_S_D"),
    "E": ("TIT_222_E", "PIT_228_E", "TIT_216_E", "PIT_229_E", "FIT_216_E", "SE_02_S_E"),
}
# chromatograph tag AI_002_<key>: component name in peng_robinson.py
GAS_TAGS = {"C1": "methane", "C2": "ethane", "C3": "propane", "C6": "hexane", "CO2": "co2",
            "IC4": "ibutane", "IC5": "ipentane", "N2": "n2", "NC4": "butane", "NC5": "pentane"}

FIELD = {
    "unit": pl.String,              # A to E
    "timestamp": pl.String,         # "2019-02-08 00:00:00", plant time
    "split": pl.String,             # train or test, by date (F7)
    "steady": pl.Boolean,           # F6
    "speed_rpm": pl.Float64,
    "flow_acfm": pl.Float64,        # inlet volume flow
    "head_ft_lbf_lbm": pl.Float64,  # polytropic head
    "hnn": pl.Float64,              # head / speed^2
    "eff_poly": pl.Float64,
    "pressure_ratio": pl.Float64,
    "mass_lbm_min": pl.Float64,
    "ps_kpa": pl.Float64,           # the six tags, as read
    "ts_c": pl.Float64,
    "pd_kpa": pl.Float64,
    "td_c": pl.Float64,
    "flow_m3h": pl.Float64,
    "z_suction": pl.Float64,        # compressibility at suction
    "molar_mass": pl.Float64,       # g/mol, from the chromatograph
    "k_ideal": pl.Float64,          # ideal-gas cp/cv at suction temperature
    "zrt_m_ft_lbf_lbm": pl.Float64, # Z R T / M at suction
}


def number(text):
    """A float, or None for the historian's text codes and empty cells."""                # F2
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def mad_ok(values: list[float]) -> list[bool]:
    """True where a value is within 3 robust standard deviations of the median."""
    median = statistics.median(values)
    mad = 1.4826 * statistics.median(abs(v - median) for v in values)
    return [abs(v - median) <= 3 * mad for v in values]


def steady_flags(records: list[dict]) -> None:
    """Rule F6. Sets record["steady"] in place, one unit at a time."""
    for unit in UNIT_TAGS:
        group = [r for r in records if r["unit"] == unit]
        if not group:
            continue
        flow_per_speed = [r["flow_acfm"] / r["speed_rpm"] for r in group]
        median = statistics.median(flow_per_speed)
        flow_ok = [0.6 * median <= q <= 1.4 * median for q in flow_per_speed]
        hnn_ok = mad_ok([r["hnn"] for r in group])
        eff_ok = mad_ok([r["eff_poly"] for r in group])
        for r, a, b, c in zip(group, flow_ok, hnn_ok, eff_ok):
            r["steady"] = a and b and c


def main():
    common.ensure_dirs()
    with open(SOURCE_FILE, newline="") as f:
        reader = csv.reader(f)
        header = [name.replace(TAG_PREFIX, "") for name in next(reader)]
        table = [dict(zip(header, row)) for row in reader]

    stats = {"time_stamps": len(table), "unit_records": len(table) * len(UNIT_TAGS),
             "F2_missing_a_value": 0, "F3_failed_screening": 0, "F4_no_solution": 0,
             "F5_efficiency_out_of_range": 0}
    records = []
    for unit, tags in UNIT_TAGS.items():
        for row in table:
            values = [number(row.get(tag)) for tag in tags]
            gas = {name: number(row.get(f"AI_002_{key}")) for key, name in GAS_TAGS.items()}
            if any(v is None for v in values) or any(v is None for v in gas.values()):   # F2
                stats["F2_missing_a_value"] += 1
                continue
            ts, ps, td, pd, flow, speed = values                                         # F1
            if speed < 3000 or flow <= 0 or ps <= 0 or pd <= ps * 1.05 or td <= ts + 5:  # F3
                stats["F3_failed_screening"] += 1
                continue
            mixture = peng_robinson.Mixture({name: max(x, 0.0) for name, x in gas.items()})
            t_suction = ts + 273.15
            try:                                                                         # F4
                rho, head_j_kg, eff, z = peng_robinson.polytropic(
                    mixture, ps * 1e3, t_suction, pd * 1e3, td + 273.15)
            except (ValueError, ZeroDivisionError):
                stats["F4_no_solution"] += 1
                continue
            if not 0.4 < eff < 1.0:                                                      # F5
                stats["F5_efficiency_out_of_range"] += 1
                continue
            head = head_j_kg / convert.J_KG_PER_FT_LBF_LBM
            records.append({
                "unit": unit,
                "timestamp": row[""],
                "split": "test" if row[""] >= TEST_FROM else "train",                    # F7
                "steady": False,
                "speed_rpm": speed,
                "flow_acfm": float(convert.flow_m3_h_to_acfm(flow)),
                "head_ft_lbf_lbm": head,
                "hnn": head / speed**2,
                "eff_poly": eff,
                "pressure_ratio": pd / ps,
                "mass_lbm_min": flow / 3600.0 * rho * KG_S_TO_LBM_MIN,
                "ps_kpa": ps, "ts_c": ts, "pd_kpa": pd, "td_c": td, "flow_m3h": flow,
                "z_suction": z,
                "molar_mass": mixture.molar_mass * 1000.0,
                "k_ideal": mixture.k_ideal(t_suction),
                "zrt_m_ft_lbf_lbm": z * peng_robinson.R * t_suction / mixture.molar_mass
                                    / convert.J_KG_PER_FT_LBF_LBM,
            })
    steady_flags(records)                                                                # F6

    stats["records"] = len(records)
    stats["steady"] = sum(r["steady"] for r in records)
    for key, value in EXPECTED.items():
        assert stats[key] == value, f"{key}: got {stats[key]:,}, the proposal says {value:,}"
    for unit in UNIT_TAGS:
        stats[f"unit_{unit}_records"] = sum(r["unit"] == unit for r in records)
        stats[f"unit_{unit}_steady"] = sum(r["unit"] == unit and r["steady"] for r in records)
    for split in ("train", "test"):
        stats[f"steady_{split}"] = sum(r["steady"] and r["split"] == split for r in records)

    pl.DataFrame(records, schema=FIELD).write_parquet(FIELD_FILE)
    (common.RESULTS / "load_field.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<40} {value:>10,}")


if __name__ == "__main__":
    main()
