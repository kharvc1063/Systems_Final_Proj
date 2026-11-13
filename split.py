"""Stage: the train/test splits. points.parquet and lines.parquet -> processed/splits.parquet.

    uv run python split.py

The rules come from the proposal (section 3, Split) and Mihir's evaluation design. The split
is made inside one map, because each compressor gets its own fit.

Three schemes:

  gap           Gaps within a map. The interior of each speed line (every point but the first
                and the last) is cut into blocks by flow: block k covers the k-th 20% of the
                interior flow range. A fold holds out one block. The first point (surge) and the
                last point (choke end) of every line always stay in training, so this tests
                interpolation only. On NASA lines, with 3 or 4 interior points, a block is
                one point, so NASA is leave-one-out.
  edge          The line ends, tested on their own. A fold holds out the points within 20% of
                the flow range from surge, or from the choke end.
  unseen_line   Unseen speeds. A fold holds out one whole speed line. task says whether its
                speed lies between the training speeds (interpolation) or outside them
                (extrapolation).

Single-point lines (NASA TP-1337 at 50, 60 and 80% speed) are test points only. They are held
out in the unseen_line scheme and never trained on in any scheme.

Each row of splits.parquet is one held-out point in one fold. A fold's training set is every
other point of the same map, minus the single-point lines. train_and_test() returns both sets,
so no one has to rewrite that rule.

Inner folds, for nested validation (choosing a degree or any other setting), are not stored.
inner_folds() builds them from a fold's training set with the same rules, so they are the same
for everyone:
  gap and edge folds   inner fold k holds out block k of every training line at once
  unseen_line folds    each training line is held out once
"""
import json
import statistics

import numpy as np
import polars as pl

import common

SPLITS_FILE = common.PROCESSED / "splits.parquet"
POINTS_BENCHMARK_FILE = common.PROCESSED / "points_benchmark.parquet"    # the points the folds are built on
LINES_BENCHMARK_FILE = common.PROCESSED / "lines_benchmark.parquet"      # their speed lines

# The settings. Changing one changes the splits, so it means a new data version.
BLOCK_SHARE = 0.20        # a block covers this share of a line's interior flow range
N_BLOCKS = round(1 / BLOCK_SHARE)
MIN_BLOCK_POINTS = 1      
                          
                          
GAP_FOLD = "line"         
                          
# Thinning, from the proposal: "for the benchmark, each DATED map is thinned to 7 speed lines x
# 12 points so it resembles vendor data". Same rule as vendor_like() in the team repo, so both
# benchmarks use the same points. The full maps stay in points.parquet.
THIN_SOURCES = ("dated",)
THIN_IF_LINES_OVER = 12   # only dense maps are thinned
THIN_MIN_REL_SPEED = 0.45 # lines slower than this share of the map's top speed are left out
THIN_LINES = 7            # lines kept, evenly spaced from slowest to fastest
THIN_POINTS = 12          # points kept per line, evenly spaced, surge and choke ends always kept

SPLITS = {
    "fold_id": pl.String,       # e.g. "gap|dated_g03_c01_air_L004|B2", "unseen_line|nasa_rotor37_L002"
    "scheme": pl.String,        # gap, edge or unseen_line
    "map_id": pl.String,
    "line_id": pl.String,       # the line being tested. Null when GAP_FOLD is "map".
    "block": pl.String,         # B0 to B4 (gap), surge or choke (edge), null (unseen_line)
    "task": pl.String,          # interpolation or extrapolation
    "point_id": pl.String,      # one held-out point
}


# -- the rules, on plain lists of points (dicts). Each list is one line, sorted by flow. --------

def flow(point: dict) -> float:
    return point["flow_acfm"]


def merge_small(slots: list[list[dict]]) -> list[list[dict]]:
    """A block with fewer than MIN_BLOCK_POINTS points joins its smaller neighbour."""
    while True:
        filled = [k for k, block in enumerate(slots) if block]
        small = [k for k in filled if len(slots[k]) < MIN_BLOCK_POINTS]
        if not small or len(filled) < 2:
            return slots
        k = small[0]
        i = filled.index(k)
        neighbours = [filled[j] for j in (i - 1, i + 1) if 0 <= j < len(filled)]
        target = min(neighbours, key=lambda n: len(slots[n]))
        slots[target] = sorted(slots[target] + slots[k], key=flow)
        slots[k] = []


def interior_blocks(line: list[dict]) -> list[list[dict]]:
    """N_BLOCKS slots, slot k holding the interior points in the k-th share of the interior flow
    range. Some slots can be empty. Keeping the slot number lets inner fold k line up across lines."""
    interior = line[1:-1]
    slots: list[list[dict]] = [[] for _ in range(N_BLOCKS)]
    if not interior:
        return slots
    low, high = flow(interior[0]), flow(interior[-1])
    for point in interior:
        k = 0 if high == low else min(int(N_BLOCKS * (flow(point) - low) / (high - low)), N_BLOCKS - 1)
        slots[k].append(point)
    return merge_small(slots)


def end_blocks(line: list[dict]) -> tuple[list[dict], list[dict]]:
    """(surge block, choke block): the points within BLOCK_SHARE of the flow range from each end."""
    low, high = flow(line[0]), flow(line[-1])
    cut = BLOCK_SHARE * (high - low)
    surge = [p for p in line if flow(p) <= low + cut]
    choke = [p for p in line if flow(p) >= high - cut]
    if len(surge) < MIN_BLOCK_POINTS:
        surge = line[:MIN_BLOCK_POINTS]
    if len(choke) < MIN_BLOCK_POINTS:
        choke = line[-MIN_BLOCK_POINTS:]
    return surge, choke


def inner_fold_lists(train_lines: dict[str, list[dict]], scheme: str) -> list[list[str]]:
    """Inner folds as lists of held-out point_ids. train_lines: {line_id: points sorted by flow}."""
    if scheme == "unseen_line":
        if len(train_lines) < 2:
            return []
        return [[p["point_id"] for p in train_lines[line_id]] for line_id in sorted(train_lines)]
    folds: list[list[str]] = [[] for _ in range(N_BLOCKS)]
    for line in train_lines.values():
        for k, block in enumerate(interior_blocks(line)):
            folds[k] += [p["point_id"] for p in block]
    return [fold for fold in folds if fold]


def evenly(n_items: int, n_keep: int) -> list[int]:
    """Positions of n_keep items spread evenly over n_items, first and last included."""
    return sorted(set(np.round(np.linspace(0, n_items - 1, n_keep)).astype(int).tolist()))


def benchmark_subset(points: list[dict], maps: list[dict]) -> tuple[list[dict], list[dict]]:
    """(points, lines) the folds are built on: every map as it is, except dense DATED maps,
    which are thinned. Lines are rebuilt for the points that are kept."""
    thin_maps = {m["map_id"] for m in maps if m["source"] in THIN_SOURCES}
    by_map: dict[str, dict[str, list[dict]]] = {}
    for p in points:
        by_map.setdefault(p["map_id"], {}).setdefault(p["line_id"], []).append(p)

    kept_points, kept_lines = [], []
    for map_id in sorted(by_map):
        lines = sorted(by_map[map_id].values(), key=lambda line: line[0]["speed_rpm"])
        for line in lines:
            line.sort(key=flow)
        if map_id in thin_maps and len(lines) > THIN_IF_LINES_OVER:
            top = lines[-1][0]["speed_rpm"]
            lines = [line for line in lines if line[0]["speed_rpm"] / top >= THIN_MIN_REL_SPEED]
            if len(lines) > THIN_LINES:
                lines = [lines[i] for i in evenly(len(lines), THIN_LINES)]
            lines = [[line[i] for i in evenly(len(line), THIN_POINTS)] if len(line) > THIN_POINTS else line
                     for line in lines]
        for line in lines:
            kept_points += line
            kept_lines.append({"line_id": line[0]["line_id"], "map_id": map_id, "speed_rpm": line[0]["speed_rpm"],
                               "n_points": len(line), "surge_flow_acfm": flow(line[0]),
                               "choke_flow_acfm": flow(line[-1])})
    return kept_points, kept_lines


def build(points: list[dict], lines: list[dict]) -> tuple[list[dict], dict]:
    """(rows of splits.parquet, block sizes per map for the report)."""
    by_line: dict[str, list[dict]] = {}
    for point in points:
        by_line.setdefault(point["line_id"], []).append(point)
    for line in by_line.values():
        line.sort(key=flow)
    by_map: dict[str, list[str]] = {}
    for line in lines:
        by_map.setdefault(line["map_id"], []).append(line["line_id"])
    full = {line["line_id"] for line in lines if line["n_points"] >= 2}

    rows: list[dict] = []
    block_sizes: dict[str, list[int]] = {}

    def add(scheme, map_id, line_id, block, task, held):
        key = line_id if line_id is not None else map_id
        fold_id = f"{scheme}|{key}" + (f"|{block}" if block is not None else "")
        for point in held:
            rows.append({"fold_id": fold_id, "scheme": scheme, "map_id": map_id, "line_id": line_id,
                         "block": block, "task": task, "point_id": point["point_id"]})

    for map_id in sorted(by_map):
        map_lines = sorted(by_map[map_id], key=lambda l: by_line[l][0]["speed_rpm"])
        full_lines = [l for l in map_lines if l in full]

        gap = {l: interior_blocks(by_line[l]) for l in full_lines}
        ends = {l: end_blocks(by_line[l]) for l in full_lines}
        block_sizes[map_id] = [len(b) for l in full_lines for b in gap[l] if b]

        if GAP_FOLD == "line":
            for l in full_lines:
                for k, block in enumerate(gap[l]):
                    if block:
                        add("gap", map_id, l, f"B{k}", "interpolation", block)
                for name, block in zip(("surge", "choke"), ends[l]):
                    add("edge", map_id, l, name, "extrapolation", block)
        else:
            for k in range(N_BLOCKS):
                held = [p for l in full_lines for p in gap[l][k]]
                if held:
                    add("gap", map_id, None, f"B{k}", "interpolation", held)
            for i, name in enumerate(("surge", "choke")):
                add("edge", map_id, None, name, "extrapolation", [p for l in full_lines for p in ends[l][i]])

        speed = {l: by_line[l][0]["speed_rpm"] for l in map_lines}
        for l in map_lines:
            others = [speed[o] for o in full_lines if o != l]
            if not others:
                continue
            task = "interpolation" if min(others) < speed[l] < max(others) else "extrapolation"
            add("unseen_line", map_id, l, None, task, by_line[l])

    return rows, block_sizes


def check(rows: list[dict], points: list[dict], lines: list[dict]) -> dict:
    """The rules, checked on the output. Returns the counts for results/split.json."""
    full = {line["line_id"] for line in lines if line["n_points"] >= 2}
    by_line: dict[str, list[dict]] = {}
    for point in points:
        by_line.setdefault(point["line_id"], []).append(point)
    for line in by_line.values():
        line.sort(key=flow)
    map_of = {p["point_id"]: p["map_id"] for p in points}
    line_of = {p["point_id"]: p["line_id"] for p in points}
    map_points: dict[str, int] = {}
    for p in points:
        if p["line_id"] in full:
            map_points[p["map_id"]] = map_points.get(p["map_id"], 0) + 1

    held_in: dict[str, list[str]] = {}
    folds: dict[str, list[dict]] = {}
    for row in rows:
        assert map_of[row["point_id"]] == row["map_id"], f"{row['fold_id']} holds out a point from another map"
        held_in.setdefault(row["scheme"], []).append(row["point_id"])
        folds.setdefault(row["fold_id"], []).append(row)

    # gap: every interior point of a full line held out exactly once, no line end ever
    interior = [p["point_id"] for l in full for p in by_line[l][1:-1]]
    ends = {p["point_id"] for l in full for p in (by_line[l][0], by_line[l][-1])}
    assert sorted(held_in.get("gap", [])) == sorted(interior), "gap folds must hold out each interior point once"
    assert not ends & set(held_in.get("gap", [])), "a line end was held out in a gap fold"
    # unseen_line: every point held out exactly once. A line that is the only full line of its
    # map has nothing to train on, so it has no unseen_line fold (Rotor 37: gap tests only)
    full_in_map: dict[str, int] = {}
    for l in full:
        full_in_map[by_line[l][0]["map_id"]] = full_in_map.get(by_line[l][0]["map_id"], 0) + 1
    testable = [p["point_id"] for p in points
                if full_in_map.get(p["map_id"], 0) - (1 if p["line_id"] in full else 0) > 0]
    assert sorted(held_in.get("unseen_line", [])) == sorted(testable), \
        "unseen_line folds must hold out each point once"
    # no single-point line in gap or edge
    assert all(line_of[i] in full for s in ("gap", "edge") for i in held_in.get(s, [])), \
        "a single-point line appeared in a gap or edge fold"
    # every fold leaves something to train on
    for fold_id, fold in folds.items():
        held_full = sum(1 for r in fold if line_of[r["point_id"]] in full)
        assert map_points[fold[0]["map_id"]] - held_full > 0, f"{fold_id} leaves nothing to train on"

    stats = {"rows": len(rows), "folds": len(folds)}
    for scheme in ("gap", "edge", "unseen_line"):
        stats[f"folds_{scheme}"] = len({r["fold_id"] for r in rows if r["scheme"] == scheme})
        stats[f"rows_{scheme}"] = sum(1 for r in rows if r["scheme"] == scheme)
    unseen = {r["fold_id"]: r["task"] for r in rows if r["scheme"] == "unseen_line"}
    stats["unseen_line_interpolation"] = sum(t == "interpolation" for t in unseen.values())
    stats["unseen_line_extrapolation"] = sum(t == "extrapolation" for t in unseen.values())

    # unseen_line folds whose training set has fewer than 2 lines cannot run an inner
    # leave-one-line-out loop, so no setting can be chosen on them
    lines_in_map: dict[str, int] = {}
    for l in full:
        m = by_line[l][0]["map_id"]
        lines_in_map[m] = lines_in_map.get(m, 0) + 1
    stats["unseen_line_folds_without_inner_loop"] = sum(
        1 for fold in folds.values() if fold[0]["scheme"] == "unseen_line"
        and lines_in_map[fold[0]["map_id"]] - (1 if fold[0]["line_id"] in full else 0) < 2)
    return stats


# -- for the people who use the splits ---------------------------------------------------------

def train_and_test(points: pl.DataFrame, lines: pl.DataFrame, splits: pl.DataFrame,
                   fold_id: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(training points, held-out points) of one fold."""
    fold = splits.filter(pl.col("fold_id") == fold_id)
    assert fold.height, f"no fold called {fold_id}"
    held = fold["point_id"].to_list()
    full_lines = lines.filter(pl.col("n_points") >= 2)["line_id"].to_list()
    in_map = points.filter(pl.col("map_id") == fold["map_id"][0])
    test = in_map.filter(pl.col("point_id").is_in(held))
    train = in_map.filter(~pl.col("point_id").is_in(held) & pl.col("line_id").is_in(full_lines))
    return train, test


def inner_folds(train: pl.DataFrame, scheme: str) -> list[list[str]]:
    """Inner folds for nested validation, as lists of held-out point_ids, from a fold's training set."""
    train_lines: dict[str, list[dict]] = {}
    for point in train.sort("flow_acfm").to_dicts():
        train_lines.setdefault(point["line_id"], []).append(point)
    return inner_fold_lists(train_lines, scheme)


# -----------------------------------------------------------------------------------------------

def main():
    common.ensure_dirs()
    all_points = pl.read_parquet(common.POINTS_FILE).to_dicts()
    maps = pl.read_parquet(common.MAPS_FILE).to_dicts()

    points, lines = benchmark_subset(all_points, maps)
    pl.DataFrame(points, schema=common.POINTS).write_parquet(POINTS_BENCHMARK_FILE)
    pl.DataFrame(lines, schema=common.LINES).write_parquet(LINES_BENCHMARK_FILE)

    rows, block_sizes = build(points, lines)
    stats = {"points_in_tables": len(all_points), "points_in_benchmark": len(points),
             "lines_in_benchmark": len(lines)}
    stats.update(check(rows, points, lines))
    pl.DataFrame(rows, schema=SPLITS).write_parquet(SPLITS_FILE)

    stats["settings"] = {"BLOCK_SHARE": BLOCK_SHARE, "MIN_BLOCK_POINTS": MIN_BLOCK_POINTS, "GAP_FOLD": GAP_FOLD,
                         "THIN_LINES": THIN_LINES, "THIN_POINTS": THIN_POINTS,
                         "THIN_MIN_REL_SPEED": THIN_MIN_REL_SPEED, "THIN_IF_LINES_OVER": THIN_IF_LINES_OVER}
    source_of = {m["map_id"]: m["source"] for m in maps}
    for source in sorted(set(source_of.values())):
        sizes = [n for map_id, s in block_sizes.items() if source_of[map_id] == source for n in s]
        stats[f"gap_block_points_{source}"] = [min(sizes), statistics.median(sizes), max(sizes)]
    (common.RESULTS / "split.json").write_text(json.dumps(stats, indent=2))

    for key, value in stats.items():
        if key == "settings":
            continue
        shown = f"{value[0]} / {value[1]:g} / {value[2]}" if isinstance(value, list) else f"{value:,}"
        print(f"  {key:<44} {shown:>12}")
    print("  (gap block points are min / median / max)")


if __name__ == "__main__":
    main()