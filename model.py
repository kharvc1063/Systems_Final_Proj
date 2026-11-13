"""Fits the flow and efficiency models on every fold and saves the held-out predictions.

    uv run python model.py
    uv run python model.py --sources nasa_tp1337 petrobras_vendor --methods baseline poly gp

Reads splits.parquet, points_benchmark.parquet, lines_benchmark.parquet and field.parquet.
Writes processed/predictions.parquet and results/model.json.
"""
import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import polars as pl
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

import common
import load_field
import split

PREDICTIONS_FILE = common.PROCESSED / "predictions.parquet"
FIELD_SOURCE = "petrobras_field"

# target: (input columns, target column)
TARGETS = {
    "flow": (["speed_rpm", "head_ft_lbf_lbm", "hnn"], "flow_acfm"),
    "eff": (["speed_rpm", "flow_acfm", "head_ft_lbf_lbm"], "eff_poly"),
}

# one row per held-out point, target and method. y_pred is NaN when the fit failed
PREDICTIONS = {
    "fold_id": pl.String,
    "scheme": pl.String,
    "task": pl.String,
    "map_id": pl.String,
    "point_id": pl.String,
    "target": pl.String,
    "method": pl.String,
    "y_true": pl.Float64,
    "y_pred": pl.Float64,
}


class Method:
    """Standardizes inputs and target, then fits the model defined in _fit and _predict."""

    def __init__(self, target: str):
        self.target = target

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Method":
        # drop inputs that are constant or linear in the inputs before them
        std = X.std(axis=0)
        varies = std > 1e-9 * np.abs(X).max(axis=0)
        Z = (X - X.mean(axis=0)) / np.where(varies, std, 1.0)
        kept: list[int] = []
        for j in range(X.shape[1]):
            if varies[j] and np.linalg.matrix_rank(Z[:, kept + [j]]) == len(kept) + 1:
                kept.append(j)
        self.keep = np.array(kept)
        X = X[:, self.keep]
        self.x_mean, self.x_std = X.mean(axis=0), X.std(axis=0)
        self.y_mean, self.y_std = y.mean(), y.std() or 1.0
        self._fit((X - self.x_mean) / self.x_std, (y - self.y_mean) / self.y_std)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict((X[:, self.keep] - self.x_mean) / self.x_std) * self.y_std + self.y_mean


class Poly(Method):
    def __init__(self, target: str, degree: int):
        super().__init__(target)
        self.degree = degree

    def _fit(self, X, y):
        self.features = PolynomialFeatures(self.degree)
        self.model = LinearRegression().fit(self.features.fit_transform(X), y)

    def _predict(self, X):
        return self.model.predict(self.features.transform(X))


class FanLawPoly(Method):
    """Cubic fit of flow/N against head/N^2, or efficiency against flow/N."""
    DEGREE = 3

    def group(self, X):
        return X[:, 2] if self.target == "flow" else X[:, 1] / X[:, 0]

    def fit(self, X, y):
        u = self.group(X)
        v = y / X[:, 0] if self.target == "flow" else y
        self.u_mean, self.u_std = u.mean(), u.std() or 1.0
        self.v_mean, self.v_std = v.mean(), v.std() or 1.0
        self.coef = np.polyfit((u - self.u_mean) / self.u_std, (v - self.v_mean) / self.v_std, self.DEGREE)
        return self

    def predict(self, X):
        v = np.polyval(self.coef, (self.group(X) - self.u_mean) / self.u_std) * self.v_std + self.v_mean
        return v * X[:, 0] if self.target == "flow" else v


class ThinPlateSpline(Method):
    def _fit(self, X, y):
        self.model = RBFInterpolator(X, y, kernel="thin_plate_spline", smoothing=1e-3)

    def _predict(self, X):
        return self.model(X)


class GaussianProcess(Method):
    def _fit(self, X, y):
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(X.shape[1]), (1e-2, 1e3))
                  + WhiteKernel(1e-5, (1e-10, 1e-1)))
        self.model = GaussianProcessRegressor(kernel, n_restarts_optimizer=0, random_state=0).fit(X, y)

    def _predict(self, X):
        return self.model.predict(X)


class NeuralNet(Method):
    SEEDS = (0, 1, 2)

    def _fit(self, X, y):
        self.models = [MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", solver="lbfgs",
                                    alpha=1e-4, max_iter=500, random_state=seed).fit(X, y)
                       for seed in self.SEEDS]

    def _predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


class SupportVector(Method):
    def _fit(self, X, y):
        self.model = SVR(C=30.0, epsilon=0.005, gamma="scale").fit(X, y)

    def _predict(self, X):
        return self.model.predict(X)


class BoostedTrees(Method):
    def _fit(self, X, y):
        self.model = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                               subsample=0.8, random_state=0).fit(X, y)

    def _predict(self, X):
        return self.model.predict(X)


DEGREES = (2, 3, 4, 5)
DEFAULT_DEGREE = 3

# poly, baseline and spline_gp are handled in run_fold
METHODS = {
    "fanlaw_poly": FanLawPoly,
    "tps": ThinPlateSpline,
    "gp": GaussianProcess,
    "mlp": NeuralNet,
    "svr": SupportVector,
    "gbt": BoostedTrees,
}
ALL_METHODS = ("baseline", "poly", *METHODS, "spline_gp")


def fit_predict(model: Method, X_train, y_train, X_test) -> np.ndarray:
    """Fits the model and predicts X_test. Returns NaN if the fit fails."""
    try:
        return model.fit(X_train, y_train).predict(X_test)
    except (np.linalg.LinAlgError, ValueError):
        return np.full(len(X_test), np.nan)


def linear(x: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Linear interpolation of y at x, extended past both ends."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    out = np.interp(at, x, y)
    low, high = at < x[0], at > x[-1]
    if x[1] != x[0]:
        out[low] = y[0] + (at[low] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    if x[-1] != x[-2]:
        out[high] = y[-1] + (at[high] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return out


def flow_at_head(flow: np.ndarray, head: np.ndarray, h: float) -> float:
    """Flow at head h along a speed line. Uses the falling-head segment if h is crossed twice."""
    order = np.argsort(flow)
    q, H = flow[order], head[order]
    crossings = []
    for k in range(len(q) - 1):
        if H[k] != H[k + 1] and min(H[k], H[k + 1]) <= h <= max(H[k], H[k + 1]):
            at = q[k] + (h - H[k]) * (q[k + 1] - q[k]) / (H[k + 1] - H[k])
            crossings.append((H[k + 1] < H[k], at))
    if crossings:
        falling = [at for down, at in crossings if down]
        return max(falling) if falling else max(at for _, at in crossings)
    k = 0 if abs(H[0] - h) <= abs(H[-1] - h) else len(q) - 2
    if H[k + 1] == H[k]:
        return q[0] if k == 0 else q[-1]
    return q[k] + (h - H[k]) * (q[k + 1] - q[k]) / (H[k + 1] - H[k])


def baseline(target: str, train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """Interpolates on the point's own line, or fan-law scales the nearest line when its own line
    has fewer than two training points."""
    y_column = TARGETS[target][1]
    lines = {key[0]: rows for key, rows in train.partition_by("line_id", as_dict=True).items()}
    usable = {l: rows for l, rows in lines.items() if rows.height >= 2}
    speeds = {l: rows["speed_rpm"][0] for l, rows in usable.items()}
    out = np.full(test.height, np.nan)
    if not usable:
        return out
    for i, p in enumerate(test.iter_rows(named=True)):
        if p["line_id"] in usable:
            ref, ratio = usable[p["line_id"]], 1.0
        else:
            nearest = min(speeds, key=lambda l: abs(speeds[l] - p["speed_rpm"]))
            ref, ratio = usable[nearest], p["speed_rpm"] / speeds[nearest]
        flow, head = ref["flow_acfm"].to_numpy(), ref["head_ft_lbf_lbm"].to_numpy()
        if target == "flow":
            out[i] = flow_at_head(flow, head, p["head_ft_lbf_lbm"] / ratio**2) * ratio
        else:
            at = np.array([p["flow_acfm"] / ratio])
            out[i] = linear(flow, ref[y_column].to_numpy(), at)[0]
    return out


def usable_rows(frame: pl.DataFrame, target: str) -> pl.DataFrame:
    return frame.filter(pl.col(TARGETS[target][1]).is_not_null())


def arrays(frame: pl.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    x_columns, y_column = TARGETS[target]
    return frame.select(x_columns).to_numpy(), frame[y_column].to_numpy()


def score(target: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean percent error for flow, mean percentage-point error for efficiency."""
    if np.isnan(y_pred).any():
        return np.inf
    if target == "flow":
        return float(np.mean(np.abs(y_pred - y_true) / y_true) * 100.0)
    return float(np.mean(np.abs(y_pred - y_true)) * 100.0)


def choose_degree(target: str, train: pl.DataFrame, inner: list[list[str]]) -> int:
    """Picks the polynomial degree with the lowest error on the inner folds."""
    truth, preds = [], {d: [] for d in DEGREES}
    for held in inner:
        inner_test = train.filter(pl.col("point_id").is_in(held))
        inner_train = train.filter(~pl.col("point_id").is_in(held))
        if inner_test.height == 0 or inner_train.height < 2:
            continue
        X_tr, y_tr = arrays(inner_train, target)
        X_te, y_te = arrays(inner_test, target)
        truth.append(y_te)
        for d in DEGREES:
            preds[d].append(fit_predict(Poly(target, d), X_tr, y_tr, X_te))
    if not truth:
        return DEFAULT_DEGREE
    y_true = np.concatenate(truth)
    scores = {d: score(target, y_true, np.concatenate(preds[d])) for d in DEGREES}
    best = min(DEGREES, key=lambda d: scores[d])
    return best if np.isfinite(scores[best]) else DEFAULT_DEGREE


def run_fold(fold: dict, train: pl.DataFrame, test: pl.DataFrame, inner: list[list[str]],
             methods: list[str]) -> list[dict]:
    """Predicts the held-out points of one fold for both targets and every method."""
    rows = []
    for target in TARGETS:
        tr, te = usable_rows(train, target), usable_rows(test, target)
        if te.height == 0 or tr.height < 2:
            continue
        X_tr, y_tr = arrays(tr, target)
        X_te, y_te = arrays(te, target)
        fitted: dict[str, np.ndarray] = {}

        def get(name):
            if name not in fitted:
                fitted[name] = fit_predict(METHODS[name](target), X_tr, y_tr, X_te)
            return fitted[name]

        for name in methods:
            if name == "baseline":
                # field data: linear fit on the same inputs
                if "line_id" in te.columns:
                    y_pred = baseline(target, tr, te)
                else:
                    y_pred = fit_predict(Poly(target, 1), X_tr, y_tr, X_te)
            elif name == "poly":
                kept = set(tr["point_id"].to_list())
                inner_t = [ids for ids in ([i for i in held if i in kept] for held in inner) if ids]
                degree = choose_degree(target, tr, inner_t)
                y_pred = fit_predict(Poly(target, degree), X_tr, y_tr, X_te)
            elif name == "spline_gp":
                y_pred = 0.5 * get("tps") + 0.5 * get("gp")
            else:
                y_pred = get(name)
            for point_id, t, p in zip(te["point_id"].to_list(), y_te, y_pred):
                rows.append({**fold, "point_id": point_id, "target": target, "method": name,
                             "y_true": float(t), "y_pred": float(p)})
    return rows


def run_map(map_id: str, points: pl.DataFrame, lines: pl.DataFrame, splits: pl.DataFrame,
            methods: list[str]) -> list[dict]:
    """Runs every fold of one map."""
    warnings.filterwarnings("ignore")
    rows = []
    with threadpool_limits(1):
        for (fold_id,), held in splits.partition_by("fold_id", as_dict=True, maintain_order=True).items():
            first = held.row(0, named=True)
            fold = {"fold_id": fold_id, "scheme": first["scheme"], "task": first["task"], "map_id": map_id}
            train, test = split.train_and_test(points, lines, splits, fold_id)
            inner = split.inner_folds(train, first["scheme"]) if "poly" in methods else []
            rows += run_fold(fold, train, test, inner, methods)
    return rows


def run_field_unit(unit: str, records: pl.DataFrame, methods: list[str]) -> list[dict]:
    """Trains one field unit on the period before July 2020 and tests on the rest."""
    warnings.filterwarnings("ignore")
    map_id = f"utgca_unit_{unit}"
    records = records.sort("timestamp").with_columns(point_id=pl.lit(f"{map_id}_") + pl.col("timestamp"))
    train = records.filter(pl.col("split") == "train")
    test = records.filter(pl.col("split") == "test")
    inner = [list(block) for block in np.array_split(train["point_id"].to_list(), split.N_BLOCKS) if len(block)]
    fold = {"fold_id": f"chronological|{map_id}", "scheme": "chronological", "task": "extrapolation",
            "map_id": map_id}
    with threadpool_limits(1):
        return run_fold(fold, train, test, inner, methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", choices=[*common.SOURCES, FIELD_SOURCE],
                        default=[*common.SOURCES, FIELD_SOURCE])
    parser.add_argument("--maps", nargs="+", help="only these map_ids or field units such as utgca_unit_A")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(ALL_METHODS))
    parser.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    args = parser.parse_args()

    common.ensure_dirs()
    start = time.perf_counter()
    maps = pl.read_parquet(common.MAPS_FILE).filter(pl.col("source").is_in(args.sources))
    if args.maps:
        maps = maps.filter(pl.col("map_id").is_in(args.maps))
    points = pl.read_parquet(split.POINTS_BENCHMARK_FILE)
    lines = pl.read_parquet(split.LINES_BENCHMARK_FILE)
    splits = pl.read_parquet(split.SPLITS_FILE)

    # submit the largest jobs first
    by_size = (points.filter(pl.col("map_id").is_in(maps["map_id"].implode()))
               .group_by("map_id").len().sort(["len", "map_id"], descending=[True, False])["map_id"].to_list())
    jobs, submitted = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        if FIELD_SOURCE in args.sources:
            field = pl.read_parquet(load_field.FIELD_FILE).filter(pl.col("steady"))
            for (unit,), records in sorted(field.partition_by("unit", as_dict=True).items()):
                if not args.maps or f"utgca_unit_{unit}" in args.maps:
                    submitted.append(f"utgca_unit_{unit}")
                    jobs.append(pool.submit(run_field_unit, unit, records, args.methods))
        for map_id in by_size:
            submitted.append(map_id)
            jobs.append(pool.submit(run_map, map_id, points.filter(pl.col("map_id") == map_id),
                                    lines.filter(pl.col("map_id") == map_id),
                                    splits.filter(pl.col("map_id") == map_id), args.methods))
        if not jobs:
            raise SystemExit("no map or field unit matches --sources and --maps")
        predictions = []
        for n, job in enumerate(as_completed(jobs), start=1):
            predictions += job.result()
            print(f"\r  {n}/{len(jobs)} maps and field units", end="", flush=True)
    print()

    predictions = pl.DataFrame(predictions, schema=PREDICTIONS).sort("fold_id", "point_id", "target", "method")
    predictions.write_parquet(PREDICTIONS_FILE)

    stats = {
        "sources": args.sources,
        "maps": args.maps,
        "methods": args.methods,
        "maps_and_units": len(jobs),
        "without_predictions": sorted(set(submitted) - set(predictions["map_id"].to_list())),
        "folds": predictions["fold_id"].n_unique(),
        "prediction_rows": predictions.height,
        "failed_predictions": dict(predictions.filter(pl.col("y_pred").is_nan())
                                   .group_by("method").len().sort("method").iter_rows()),
        "seconds": round(time.perf_counter() - start, 1),
    }
    (common.RESULTS / "model.json").write_text(json.dumps(stats, indent=2))
    for key, value in stats.items():
        print(f"  {key:<20} {value}")


if __name__ == "__main__":
    main()
