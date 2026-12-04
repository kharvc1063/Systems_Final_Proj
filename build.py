"""Stage: processed/clean.parquet -> maps.parquet, lines.parquet, points.parquet.

    uv run python build.py

Every loader writes the same record layout (common.RECORDS), and validate.py keeps the
points that pass the gate. This stage turns them into the three contract tables: it numbers
the speed lines of each map by speed and the points of each line by flow, computes hnn, and
labels each point's zone. The IDs and the zone rule are applied here once, for every source.
"""

import json

import polars as pl

import common


def zone_of(flow: float, surge_flow: float, choke_flow: float) -> str | None:
    """Zone of a point on a line that runs from surge_flow to choke_flow."""
    span = choke_flow - surge_flow
    if span <= 0:                           # a line with a single point has no zones
        return None
    if flow <= surge_flow + common.ZONE_FRACTION * span:
        return "near_surge"
    if flow >= choke_flow - common.ZONE_FRACTION * span:
        return "near_choke"
    return "mid_map"


def build(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(maps, lines, points) as lists of rows."""
    by_map: dict[str, list[dict]] = {}
    for record in records:
        by_map.setdefault(record["map_id"], []).append(record)

    maps, lines, points = [], [], []
    for map_id in sorted(by_map):
        rows = by_map[map_id]
        facts = {(r["source"], r["kind"], r["machine_id"]) for r in rows}
        assert len(facts) == 1, f"{map_id}: source, kind and machine_id must not vary within a map"
        source, kind, machine_id = facts.pop()
        maps.append({"map_id": map_id, "source": source, "kind": kind, "machine_id": machine_id})

        for k, speed in enumerate(sorted({r["speed_rpm"] for r in rows})):
            line_id = f"{map_id}_L{k:03d}"
            on_line = sorted((r for r in rows if r["speed_rpm"] == speed), key=lambda r: r["flow_acfm"])
            surge_flow, choke_flow = on_line[0]["flow_acfm"], on_line[-1]["flow_acfm"]
            lines.append({
                "line_id": line_id, "map_id": map_id, "speed_rpm": speed, "n_points": len(on_line),
                "surge_flow_acfm": surge_flow, "choke_flow_acfm": choke_flow,
            })
            for j, r in enumerate(on_line):
                points.append({
                    "point_id": f"{line_id}_P{j:03d}",
                    "line_id": line_id,
                    "map_id": map_id,
                    "speed_rpm": speed,
                    "flow_acfm": r["flow_acfm"],
                    "head_ft_lbf_lbm": r["head_ft_lbf_lbm"],
                    "hnn": r["head_ft_lbf_lbm"] / speed**2,
                    "eff_poly": r["eff_poly"],
                    "eff_interpolated": r["eff_interpolated"],
                    "zone": zone_of(r["flow_acfm"], surge_flow, choke_flow),
                    "source_row": r["source_row"],
                })
    return maps, lines, points


def main():
    common.ensure_dirs()
    clean = common.PROCESSED / "clean.parquet"
    if not clean.exists():
        raise SystemExit("no processed/clean.parquet yet. Run validate.py first")
    records = pl.read_parquet(clean).to_dicts()
    maps, lines, points = build(records)

    assert len(points) == len(records), "every record must become exactly one point"
    assert len({p["point_id"] for p in points}) == len(points), "point_id must be unique"

    pl.DataFrame(maps, schema=common.MAPS).write_parquet(common.MAPS_FILE)
    pl.DataFrame(lines, schema=common.LINES).write_parquet(common.LINES_FILE)
    pl.DataFrame(points, schema=common.POINTS).write_parquet(common.POINTS_FILE)

    stats = {"records_in": len(records), "maps": len(maps), "lines": len(lines), "points": len(points)}
    for zone in (*common.ZONES, None):
        stats[f"zone_{zone}"] = sum(p["zone"] == zone for p in points)
    stats["eff_null"] = sum(p["eff_poly"] is None for p in points)
    (common.RESULTS / "build.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<20} {value:>7,}")


if __name__ == "__main__":
    main()