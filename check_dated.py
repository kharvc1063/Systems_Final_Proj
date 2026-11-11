"""Checks the DATED selection rule against the counts in the proposal.
"""
import polars as pl

from common import DATA

MAP = ["geom_id", "fluid", "in_T", "in_P"]      # one map: a geometry at one inlet condition

df = pl.read_parquet(DATA / "dated" / "dated_real_map.parquet")
print("rows            ", df.height)
print("converged       ", df.filter(pl.col("comp_valid")).height)
print("geometries      ", df["geom_id"].n_unique())
print("fluids          ", sorted(df["fluid"].unique().to_list()))
print("candidate maps  ", df.select(MAP).n_unique())

ok = df.filter(
    pl.col("comp_valid")
    & pl.col("comp_eta_tt").is_between(0, 1)
    & (pl.col("comp_pr") >= 1.0005)
)
lines = ok.group_by(MAP + ["in_mach_tip"]).len().filter(pl.col("len") >= 4)
maps = (
    lines.group_by(MAP)
    .agg(n_lines=pl.len(), n_points=pl.col("len").sum())
    .filter(pl.col("n_lines") >= 4)
)
print("maps kept       ", maps.height)
print("speed lines kept", maps["n_lines"].sum())
print("points kept     ", maps["n_points"].sum())