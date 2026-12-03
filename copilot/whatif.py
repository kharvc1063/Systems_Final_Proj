"""What-if predictions: the 8 ensemble methods refit on one unit's training records, so the copilot can
predict efficiency at an operating point that was never recorded.

The fit is the one model.run_field_unit does (same records, same methods, same inner blocks for the
polynomial degree), so the refit models reproduce processed/predictions.parquet on the test records
(tests/test_copilot_whatif.py checks this). model.py itself is not changed.

Predictions are only made where the models interpolate (policy.py, "What-if support"):
  - every input inside the unit's training min and max, and
  - a training record nearby, so a point inside every range but in an empty corner is refused.

Fits are cached per unit and refit when field.parquet changes. The first call for a unit takes a few
seconds (the Gaussian process, the neural nets and the boosted trees).
"""
import threading
import warnings

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

import model
import split
from copilot import data, policy

TARGET = "eff"
INPUTS = list(model.TARGETS[TARGET][0])          # speed_rpm, flow_acfm, head_ft_lbf_lbm


class Fitted:
    """One unit's fitted ensemble, its training records and the support threshold."""

    def __init__(self, unit: str, records: pl.DataFrame):
        self.unit = unit
        self.records = records                              # steady records, train and test
        self.train = model.usable_rows(records.filter(pl.col("split") == "train"), TARGET)
        X, y = model.arrays(self.train, TARGET)
        self.X = X
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)
        self.methods = self._fit(records, X, y)
        self.threshold = support_threshold(self._z(X))

    def _fit(self, records, X, y) -> dict:
        """Same steps as model.run_fold for a field unit, keeping the fitted objects."""
        train = records.filter(pl.col("split") == "train")
        blocks = np.array_split(train["point_id"].to_list(), split.N_BLOCKS)
        inner = [list(b) for b in blocks if len(b)]
        kept = set(self.train["point_id"].to_list())
        inner = [ids for ids in ([i for i in held if i in kept] for held in inner) if ids]
        out = {}
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("ignore")
            for name in data.ENSEMBLE:
                if name == "baseline":
                    m = model.Poly(TARGET, 1)                # field data: linear fit on the same inputs
                elif name == "poly":
                    m = model.Poly(TARGET, model.choose_degree(TARGET, self.train, inner))
                else:
                    m = model.METHODS[name](TARGET)
                try:
                    out[name] = m.fit(X, y)
                except (np.linalg.LinAlgError, ValueError):
                    out[name] = None                         # model.fit_predict gives NaN here too
        return out

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.where(self.std > 0, self.std, 1.0)

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Each method's predicted efficiency (fraction) at the rows of X (speed, flow, head)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = {}
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("ignore")
            for name, m in self.methods.items():
                out[name] = np.full(len(X), np.nan) if m is None else np.asarray(m.predict(X), dtype=float)
        return out

    def nearest(self, X: np.ndarray, k: int = 1, columns=None) -> tuple[np.ndarray, np.ndarray]:
        """(distances, indices) of the k nearest training records, in standardised inputs.
        columns: which inputs to measure on (default all three)."""
        cols = list(range(len(INPUTS))) if columns is None else columns
        Z, T = self._z(np.atleast_2d(X))[:, cols], self._z(self.X)[:, cols]
        d = np.sqrt(((Z[:, None, :] - T[None, :, :]) ** 2).sum(axis=2))
        idx = np.argsort(d, axis=1)[:, :k]
        return np.take_along_axis(d, idx, axis=1), idx

    def supported(self, X: np.ndarray) -> np.ndarray:
        """True where the nearest training record is within the support threshold."""
        d, _ = self.nearest(X)
        return d[:, 0] <= self.threshold

    def default_head(self, speed: float, flow: float) -> float:
        """Head when none is given: the training heads averaged with Gaussian weights on the distance in
        standardised speed and flow, bandwidth = the support threshold. Smooth along a flow scan (a
        nearest-records median steps and makes false crossings) and local (head is only partly set by
        speed and flow: a global fit explains about half to three quarters of its variance)."""
        d, idx = self.nearest(np.array([[speed, flow, self.mean[2]]]), k=len(self.X), columns=[0, 1])
        w = np.exp(-0.5 * (d[0] / self.threshold) ** 2)
        if w.sum() == 0:                                   # far from everything: plain nearest record
            return float(self.X[idx[0, 0], 2])
        return float((w * self.X[idx[0], 2]).sum() / w.sum())


def support_threshold(Z: np.ndarray) -> float:
    """The policy.SUPPORT_QUANTILE quantile of each training record's distance to its nearest other
    training record: how far apart the training records usually are."""
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    return float(np.quantile(d.min(axis=1), policy.SUPPORT_QUANTILE))


_cache: dict[str, tuple[int, Fitted]] = {}
_lock = threading.Lock()


def unit_records(unit: str) -> pl.DataFrame:
    """The records model.run_field_unit gets for one unit: steady, sorted, with its point_id."""
    map_id = f"{data.FIELD_PREFIX}{unit}"
    return (data.field().filter(pl.col("unit") == unit, pl.col("steady")).sort("timestamp")
            .with_columns(point_id=pl.lit(f"{map_id}_") + pl.col("timestamp")))


def fitted(unit: str) -> Fitted:
    """The unit's fitted ensemble, refit when field.parquet changes."""
    stamp = data._stamp(data.FIELD_FILE)
    with _lock:
        hit = _cache.get(unit)
        if hit is None or hit[0] != stamp:
            _cache[unit] = (stamp, Fitted(unit, unit_records(unit)))
        return _cache[unit][1]
