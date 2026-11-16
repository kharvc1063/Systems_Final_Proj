"""
Engine for Regression_Studio.py: every regression method, trained with live
iteration callbacks, and exported to a self-contained Excel VBA function.

Design rule: a trained model is stored as the exact numbers the VBA uses
(StudioModel.payload). StudioModel.predict() evaluates that payload in numpy
with the same formulas as the VBA, so "Python prediction == Excel function"
by construction. At the end of training the payload is checked against the
estimator it came from (StudioModel.fit_check).
"""
import math
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# --------------------------------------------------------------------------
# Method catalogue (drives the GUI parameter panel)
# kind: int | float | log | choice | bool
# --------------------------------------------------------------------------
P = lambda name, label, kind, default, lo=None, hi=None, choices=None, help="": dict(
    name=name, label=label, kind=kind, default=default, lo=lo, hi=hi, choices=choices, help=help)

METHODS = {
    "Polynomial (least squares)": dict(key="poly", iterative=True, params=[
        P("degree", "Degree", "int", 3, 1, 8, help="Higher = more flexible; >3 often overfits between speed lines"),
        P("ridge", "Ridge penalty", "log", 1e-12, 1e-12, 1e2, help="Shrinks coefficients; 1e-12 = plain least squares"),
        P("max_iter", "Max iterations", "int", 3000, 50, 20000, help="L-BFGS iterations shown live"),
        P("polish", "Exact solve at end", "bool", True, help="Finish with the exact least-squares solution"),
    ]),
    "Fan-law polynomial": dict(key="fanlaw", iterative=True, params=[
        P("degree", "Degree", "int", 3, 1, 6, help="Polynomial in HNN (flow) or Q/N (efficiency)"),
        P("with_speed", "Add speed term", "bool", True, help="Captures Mach effects: speed lines that do not collapse"),
        P("ridge", "Ridge penalty", "log", 1e-6, 1e-12, 1e2),
        P("max_iter", "Max iterations", "int", 3000, 50, 20000),
        P("polish", "Exact solve at end", "bool", True),
    ]),
    "Thin-plate spline": dict(key="tps", iterative=False, params=[
        P("smoothing", "Smoothing", "log", 1e-3, 1e-8, 10.0, help="0 = pass through every point; larger = smoother"),
        P("kernel", "Kernel", "choice", "thin_plate", choices=["thin_plate", "cubic", "linear"]),
    ]),
    "Gaussian process": dict(key="gp", iterative=True, params=[
        P("kernel", "Kernel", "choice", "RBF", choices=["RBF", "Matern 2.5"]),
        P("length_scale", "Initial length scale", "log", 1.0, 0.01, 100.0, help="Per-input; optimised during the fit"),
        P("noise", "Initial noise level", "log", 1e-4, 1e-9, 1e-1, help="Optimised; larger tolerates noisy data"),
        P("restarts", "Optimizer restarts", "int", 2, 0, 10),
        P("max_iter", "Max iterations / restart", "int", 300, 20, 3000),
    ]),
    "Neural network (MLP)": dict(key="nn", iterative=True, params=[
        P("layers", "Hidden layers", "int", 2, 1, 3),
        P("neurons", "Neurons per layer", "int", 32, 4, 128),
        P("activation", "Activation", "choice", "tanh", choices=["tanh", "relu", "logistic"]),
        P("solver", "Solver", "choice", "lbfgs", choices=["lbfgs", "adam"]),
        P("alpha", "L2 penalty", "log", 1e-4, 1e-7, 1e-1),
        P("learning_rate", "Learning rate (adam)", "log", 1e-3, 1e-4, 1e-1),
        P("max_iter", "Max iterations", "int", 4000, 100, 20000),
        P("ensemble", "Networks averaged", "int", 3, 1, 5, help="Averages several random starts; steadier"),
    ]),
    "Support vector regression": dict(key="svr", iterative=False, params=[
        P("C", "C (fit tightness)", "log", 30.0, 0.1, 1e4),
        P("epsilon", "Epsilon (tube width)", "log", 5e-3, 1e-4, 0.5),
        P("gamma", "Gamma (RBF width)", "log", 0.33, 1e-3, 10.0),
    ]),
    "Gradient boosting": dict(key="gbr", iterative=True, params=[
        P("n_estimators", "Trees", "int", 400, 20, 3000),
        P("max_depth", "Tree depth", "int", 3, 1, 8),
        P("learning_rate", "Learning rate", "log", 0.05, 0.005, 0.5),
        P("subsample", "Subsample", "float", 0.8, 0.3, 1.0),
    ]),
    "Ensemble: spline + Gaussian process": dict(key="ens", iterative=True, params=[
        P("smoothing", "Spline smoothing", "log", 1e-3, 1e-8, 10.0),
        P("noise", "GP initial noise", "log", 1e-4, 1e-9, 1e-1),
        P("restarts", "GP restarts", "int", 2, 0, 10),
    ]),
}


def defaults(method):
    return {p["name"]: p["default"] for p in METHODS[method]["params"]}


# --------------------------------------------------------------------------
# training control + metrics
# --------------------------------------------------------------------------
class Control:
    def __init__(self):
        self.stop = False
        self.pause = False

    def wait(self):
        while self.pause and not self.stop:
            time.sleep(0.1)
        return self.stop


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0 or not np.all(np.isfinite(p)):
        return dict(r2=np.nan, mse=np.nan, max_pct=np.nan, mean_pct=np.nan)
    nz = y != 0
    ape = np.abs((p[nz] - y[nz]) / y[nz]) * 100
    ss = np.sum((y - y.mean()) ** 2)
    return dict(r2=1 - np.sum((y - p) ** 2) / ss if ss > 0 else np.nan,
                mse=float(np.mean((y - p) ** 2)),
                max_pct=float(ape.max()) if ape.size else np.nan,
                mean_pct=float(ape.mean()) if ape.size else np.nan)


# --------------------------------------------------------------------------
# the trained model = the exported numbers
# --------------------------------------------------------------------------
@dataclass
class StudioModel:
    method: str
    kind: str
    input_names: list
    output_name: str
    pre: list                     # feature builders on raw inputs (see _features)
    post: object                  # None or ("mul", raw_input_index)
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    payload: dict
    params: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    # ---- numpy evaluation, formula-for-formula identical to the VBA ----
    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Z = _features(X, self.pre)
        Zs = (Z - self.x_mean) / self.x_std
        ys = _eval_kind(self.kind, self.payload, Zs)
        y = ys * self.y_std + self.y_mean
        if self.post is not None:
            y = y * X[:, self.post[1]]
        return y


def _features(X, pre):
    cols = []
    for f in pre:
        if f[0] == "col":
            cols.append(X[:, f[1]])
        elif f[0] == "ratio":
            cols.append(X[:, f[1]] / X[:, f[2]])
        elif f[0] == "scale":
            cols.append(X[:, f[1]] / f[2])
    return np.column_stack(cols)


def _act(name, z):
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "logistic":
        return 1.0 / (1.0 + np.exp(-z))
    return z


def _eval_kind(kind, pl, Z):
    if kind == "poly":
        pw, c = pl["powers"], pl["coef"]
        T = np.prod(Z[:, None, :] ** pw[None, :, :], axis=2)
        return T @ c
    if kind == "tps":
        C, w, pc = pl["centers"], pl["w"], pl["pcoef"]
        r2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        return _tps_phi(pl["kernel"], r2) @ w + pc[0] + Z @ pc[1:]
    if kind == "gp":
        Xt, a, ls, c = pl["X"], pl["alpha"], pl["length_scale"], pl["constant"]
        D = (Z[:, None, :] - Xt[None, :, :]) / ls
        r2 = (D ** 2).sum(axis=2)
        if pl["kernel"] == "RBF":
            K = c * np.exp(-0.5 * r2)
        else:
            r = np.sqrt(r2)
            K = c * (1 + math.sqrt(5) * r + 5.0 / 3.0 * r2) * np.exp(-math.sqrt(5) * r)
        return K @ a
    if kind == "nn":
        out = np.zeros(len(Z))
        for net in pl["nets"]:
            h = Z
            for i, (W, b) in enumerate(zip(net["W"], net["b"])):
                h = h @ W + b
                if i < len(net["W"]) - 1:
                    h = _act(pl["activation"], h)
            out += h[:, 0]
        return out / len(pl["nets"])
    if kind == "svr":
        sv, d, b, g = pl["sv"], pl["dual"], pl["b"], pl["gamma"]
        r2 = ((Z[:, None, :] - sv[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-g * r2) @ d + b
    if kind == "gbr":
        Zf = Z.astype(np.float32).astype(np.float64)     # trees compare in float32 (as VBA CSng)
        feat, thr, left, right, val, roots = (pl[k] for k in ("feat", "thr", "left", "right", "val", "roots"))
        rows = np.arange(len(Z))
        s = np.zeros(len(Z))
        for root in roots:                       # vectorised over rows, same rule as the VBA
            n = np.full(len(Z), root)
            inner = left[n] != -1
            while inner.any():
                go_left = Zf[rows, np.where(inner, feat[n], 0)] <= thr[n]
                n = np.where(inner, np.where(go_left, left[n], right[n]), n)
                inner = left[n] != -1
            s += val[n]
        return pl["init"] + pl["lr"] * s
    if kind == "ens":
        return 0.5 * (_eval_kind("tps", pl["tps"], Z) + _eval_kind("gp", pl["gp"], Z))
    raise ValueError(kind)


def _tps_phi(kernel, r2):
    r = np.sqrt(r2)
    if kernel == "thin_plate":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(r2 > 0, 0.5 * r2 * np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
        return out
    if kernel == "cubic":
        return r ** 3
    return -r                                         # linear (conditionally pos. def. with sign)


# --------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------
class Trainer:
    """fit(...) runs in a worker thread; on_event(dict) is called for every
    iteration / log line; snapshot() builds a model from the current state."""

    def __init__(self, method, params, X, y, input_names, output_name, X_test=None,
                 y_test=None, roles=None, on_event=None, control=None):
        self.method, self.params = method, dict(params)
        self.key = METHODS[method]["key"]
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        self.Xt = None if X_test is None or len(X_test) == 0 else np.asarray(X_test, float)
        self.yt = None if y_test is None or len(y_test) == 0 else np.asarray(y_test, float)
        self.input_names, self.output_name = list(input_names), output_name
        self.roles = roles or {}
        self.on_event = on_event or (lambda e: None)
        self.control = control or Control()
        self.it = 0
        self._snap = None

    # ---- shared helpers ----
    def _log(self, msg):
        self.on_event(dict(type="log", msg=msg))

    def _prepare(self):
        pre, post = [("col", i) for i in range(self.X.shape[1])], None
        if self.key == "fanlaw":
            task, sp = self.roles.get("task"), self.roles.get("speed")
            if task not in ("flow", "eff") or sp is None:
                raise ValueError("Fan-law needs the Flow or Efficiency preset (inputs: Speed, Head, HNN "
                                 "-> ACFM, or Speed, ACFM, Head -> Efficiency).")
            nref = float(np.max(self.X[:, sp]))
            if task == "flow":
                pre = [("col", self.roles["hnn"])]
                post = ("mul", sp)
            else:
                pre = [("ratio", self.roles["flow"], sp)]
            if self.params.get("with_speed", True):
                pre.append(("scale", sp, nref))
        self.pre, self.post = pre, post
        Z = _features(self.X, pre)
        t = self.y / self.X[:, post[1]] if post else self.y
        keep = Z.std(axis=0) > 1e-12 * (np.abs(Z).max(axis=0) + 1e-30)
        if not keep.all():
            self._log(f"Dropping {int((~keep).sum())} constant input column(s).")
            self.pre = [f for f, k in zip(pre, keep) if k]
            Z = Z[:, keep]
        self.x_mean, self.x_std = Z.mean(axis=0), Z.std(axis=0)
        self.y_mean, self.y_std = float(t.mean()), float(t.std() or 1.0)
        self.Zs = (Z - self.x_mean) / self.x_std
        self.ts = (t - self.y_mean) / self.y_std

    def _model(self, kind, payload, info=None):
        return StudioModel(self.method, kind, self.input_names, self.output_name, self.pre,
                           self.post, self.x_mean, self.x_std, self.y_mean, self.y_std,
                           payload, dict(self.params), info or {})

    def _report(self, model=None, objective=None, label=None, every=1):
        """Emit one iteration event with train/test metrics (model may be None)."""
        self.it += 1
        e = dict(type="iter", it=self.it, objective=objective, label=label)
        if model is not None:
            e["train"] = metrics(self.y, model.predict(self.X))
            if self.Xt is not None:
                e["test"] = metrics(self.yt, model.predict(self.Xt))
            self._snap = model
        self.on_event(e)
        return self.control.wait()

    def snapshot(self):
        return self._snap

    # ---- entry point ----
    def fit(self):
        t0 = time.time()
        self._prepare()
        fn = getattr(self, f"_fit_{self.key if self.key != 'fanlaw' else 'poly'}")
        model = fn()
        model.info.update(seconds=time.time() - t0, n_train=len(self.y),
                          n_test=0 if self.yt is None else len(self.yt))
        model.info["train"] = metrics(self.y, model.predict(self.X))
        if self.Xt is not None:
            model.info["test"] = metrics(self.yt, model.predict(self.Xt))
        return model

    # ---- polynomial / fan-law: L-BFGS iterations, optional exact polish ----
    def _fit_poly(self):
        deg = int(self.params["degree"])
        pf = PolynomialFeatures(deg)
        Phi = pf.fit_transform(self.Zs)
        powers = pf.powers_.astype(float)
        m, nt = Phi.shape
        lam = float(self.params.get("ridge", 1e-12))
        mask = np.ones(nt); mask[0] = 0.0
        self._log(f"{nt} polynomial terms, {m} points" +
                  ("  (more terms than points: expect overfitting)" if nt >= m else ""))

        def cost(w):
            r = Phi @ w - self.ts
            return 0.5 * (r @ r) / m + 0.5 * lam * np.sum(mask * w * w)

        def grad(w):
            return Phi.T @ (Phi @ w - self.ts) / m + lam * mask * w

        w0 = np.zeros(nt)
        state = dict(w=w0)

        def cb(w):
            state["w"] = w.copy()
            if self._report(self._model("poly", dict(powers=powers, coef=w.copy())), cost(w)):
                raise StopIteration

        try:
            res = minimize(cost, w0, jac=grad, method="L-BFGS-B", callback=cb,
                           options=dict(maxiter=int(self.params["max_iter"]), gtol=1e-12, ftol=1e-16))
            w = res.x
            self._log(f"L-BFGS finished after {res.nit} iterations: {res.message}")
        except StopIteration:
            w = state["w"]
            self._log("Stopped by user.")
        if self.params.get("polish", True) and not self.control.stop:
            A = Phi.T @ Phi / m + lam * np.diag(mask)
            w = np.linalg.lstsq(A, Phi.T @ self.ts / m, rcond=None)[0]
            self._report(self._model("poly", dict(powers=powers, coef=w)), cost(w), "exact solve")
            self._log("Exact least-squares solve applied.")
        terms = pf.get_feature_names_out([f"z{i+1}" for i in range(self.Zs.shape[1])])
        return self._model("poly", dict(powers=powers, coef=w), dict(terms=list(terms)))

    # ---- thin-plate spline: closed form (one step) ----
    def _tps_solve(self, Z, t, smoothing, kernel):
        n, d = Z.shape
        r2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
        K = _tps_phi(kernel, r2) + smoothing * np.eye(n)
        Pm = np.hstack([np.ones((n, 1)), Z])
        A = np.block([[K, Pm], [Pm.T, np.zeros((d + 1, d + 1))]])
        sol = np.linalg.lstsq(A, np.concatenate([t, np.zeros(d + 1)]), rcond=None)[0]
        return dict(kernel=kernel, centers=Z.copy(), w=sol[:n], pcoef=sol[n:])

    def _fit_tps(self):
        pl = self._tps_solve(self.Zs, self.ts, float(self.params["smoothing"]), self.params["kernel"])
        model = self._model("tps", pl)
        self._report(model, None, "closed-form solve")
        self._log("Spline solved in one step (no iterations needed).")
        return model

    # ---- Gaussian process: optimizer iterations on the log-marginal likelihood ----
    def _gp(self, kernel_name, ls0, noise0, restarts, max_iter, label="GP"):
        d = self.Zs.shape[1]
        base = (RBF([ls0] * d, (1e-2, 1e3)) if kernel_name == "RBF"
                else Matern([ls0] * d, (1e-2, 1e3), nu=2.5))
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(noise0, (1e-10, 1e0))

        def optimizer(obj_func, initial_theta, bounds):
            def f(th):
                v, g = obj_func(th, eval_gradient=True)
                return v, g
            def cb(th):
                v = f(th)[0]
                if self._report(None, float(v), f"{label} -log likelihood"):
                    raise StopIteration
            best = [initial_theta, f(initial_theta)[0]]
            try:
                res = minimize(f, initial_theta, jac=True, method="L-BFGS-B", bounds=bounds,
                               callback=cb, options=dict(maxiter=max_iter))
                best = [res.x, res.fun]
            except StopIteration:
                pass
            return best[0], best[1]

        gp = GaussianProcessRegressor(kernel, optimizer=optimizer, n_restarts_optimizer=restarts,
                                      normalize_y=False, random_state=0)
        gp.fit(self.Zs, self.ts)
        k = gp.kernel_
        pl = dict(kernel=kernel_name, X=self.Zs.copy(), alpha=gp.alpha_.ravel().copy(),
                  constant=float(k.k1.k1.constant_value),
                  length_scale=np.atleast_1d(k.k1.k2.length_scale).astype(float) * np.ones(d))
        self._log(f"{label} fitted kernel: {k}")
        return gp, pl

    def _fit_gp(self):
        gp, pl = self._gp(self.params["kernel"], float(self.params["length_scale"]),
                          float(self.params["noise"]), int(self.params["restarts"]),
                          int(self.params["max_iter"]))
        model = self._model("gp", pl)
        self._check(model, gp.predict(self.Zs))
        self._report(model, None, "final")
        return model

    # ---- neural network: epochs (warm-started chunks) ----
    def _fit_nn(self):
        p = self.params
        hidden = tuple([int(p["neurons"])] * int(p["layers"]))
        total, chunk = int(p["max_iter"]), max(5, int(p["max_iter"]) // 200)
        nets, sk = [], []
        for s in range(int(p["ensemble"])):
            self._log(f"Network {s+1}/{int(p['ensemble'])}: layers {hidden}, {p['activation']}, {p['solver']}")
            net = MLPRegressor(hidden_layer_sizes=hidden, activation=p["activation"], solver=p["solver"],
                               alpha=float(p["alpha"]), learning_rate_init=float(p["learning_rate"]),
                               max_iter=chunk, tol=1e-10, warm_start=True, random_state=s)
            done = 0
            while done < total:
                net.fit(self.Zs, self.ts)
                done += chunk
                cur = nets + [self._net_payload(net)]
                m = self._model("nn", dict(activation=p["activation"], nets=cur))
                if self._report(m, float(net.loss_), f"net {s+1} loss"):
                    break
                if p["solver"] == "lbfgs" and net.n_iter_ < chunk:
                    self._log(f"  converged after {done - chunk + net.n_iter_} iterations")
                    break
            nets.append(self._net_payload(net))
            sk.append(net)
            if self.control.stop:
                break
        model = self._model("nn", dict(activation=p["activation"], nets=nets))
        self._check(model, np.mean([n.predict(self.Zs) for n in sk], axis=0))
        return model

    @staticmethod
    def _net_payload(net):
        return dict(W=[w.copy() for w in net.coefs_], b=[b.copy() for b in net.intercepts_])

    # ---- SVR: closed form ----
    def _fit_svr(self):
        p = self.params
        svr = SVR(C=float(p["C"]), epsilon=float(p["epsilon"]), gamma=float(p["gamma"]))
        svr.fit(self.Zs, self.ts)
        pl = dict(sv=svr.support_vectors_.copy(), dual=svr.dual_coef_.ravel().copy(),
                  b=float(svr.intercept_[0]), gamma=float(svr._gamma))
        model = self._model("svr", pl)
        self._check(model, svr.predict(self.Zs))
        self._report(model, None, "solve")
        self._log(f"{len(pl['sv'])} support vectors.")
        return model

    # ---- gradient boosting: one tree per iteration (warm start) ----
    def _fit_gbr(self):
        p = self.params
        total, step = int(p["n_estimators"]), max(1, int(p["n_estimators"]) // 100)
        g = GradientBoostingRegressor(n_estimators=0, max_depth=int(p["max_depth"]),
                                      learning_rate=float(p["learning_rate"]),
                                      subsample=float(p["subsample"]), random_state=0, warm_start=True)
        n = 0
        while n < total:
            n = min(total, n + step)
            g.set_params(n_estimators=n)
            g.fit(self.Zs, self.ts)
            if self._report(self._model("gbr", self._gbr_payload(g)), float(g.train_score_[-1]),
                            "training loss"):
                break
        model = self._model("gbr", self._gbr_payload(g))
        self._check(model, g.predict(self.Zs))
        return model

    @staticmethod
    def _gbr_payload(g):
        feat, thr, left, right, val, roots = [], [], [], [], [], []
        off = 0
        for est in g.estimators_[:, 0]:
            t = est.tree_
            roots.append(off)
            feat += list(t.feature); thr += list(t.threshold)
            left += [c + off if c != -1 else -1 for c in t.children_left]
            right += [c + off if c != -1 else -1 for c in t.children_right]
            val += list(t.value[:, 0, 0])
            off += t.node_count
        init = float(np.ravel(g._raw_predict_init(np.zeros((1, g.n_features_in_))))[0])
        return dict(feat=np.array(feat, int), thr=np.array(thr, float), left=np.array(left, int),
                    right=np.array(right, int), val=np.array(val, float), roots=np.array(roots, int),
                    init=init, lr=float(g.learning_rate))

    # ---- ensemble ----
    def _fit_ens(self):
        p = self.params
        tps = self._tps_solve(self.Zs, self.ts, float(p["smoothing"]), "thin_plate")
        self._log("Spline part solved.")
        gp, gpl = self._gp("RBF", 1.0, float(p["noise"]), int(p["restarts"]), 300, "GP part")
        model = self._model("ens", dict(tps=tps, gp=gpl))
        self._report(model, None, "final")
        return model

    def _check(self, model, ref_scaled):
        got = _eval_kind(model.kind, model.payload, self.Zs)
        err = float(np.max(np.abs(got - ref_scaled))) if len(got) else 0.0
        model.info["export_check_max_abs_scaled"] = err
        if err > 1e-6:
            self._log(f"WARNING: exported model differs from estimator by {err:.2e} (scaled units)")


# --------------------------------------------------------------------------
# VBA export
# --------------------------------------------------------------------------
def vba_name(s, fallback="X"):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(s)).strip("_") or fallback
    return s if s[0].isalpha() else f"{fallback}_{s}"


def _num(v):
    v = float(v)
    if v == 0:
        return "0"
    s = format(v, ".17g")
    return s.replace("e", "E")


class _VBA:
    def __init__(self, fid):
        self.fid = fid
        self.decl, self.loaders, self.subs, self.load_calls = [], [], [], []

    def array(self, name, values):
        """Module-level Double array filled once from embedded text (chunked subs)."""
        vals = np.ravel(np.asarray(values, float))
        var = f"{self.fid}_{name}"
        self.decl.append(f"Private {var}() As Double")
        text = ",".join(_num(v) for v in vals)
        pieces = [text[i:i + 900] for i in range(0, len(text), 900)] or [""]
        per_sub, k = 40, 0
        sub_names = []
        for j in range(0, len(pieces), per_sub):
            k += 1
            sn = f"{var}_L{k}"
            sub_names.append(sn)
            body = "\n".join(f'    s = s & "{p}"' for p in pieces[j:j + per_sub])
            self.subs.append(f"Private Sub {sn}(ByRef s As String)\n{body}\nEnd Sub")
        calls = "\n".join(f"    {sn} s" for sn in sub_names)
        self.loaders.append(f"    s = \"\"\n{calls}\n    {var} = {self.fid}_Parse(s)")
        return var

    def module(self, header, function_code):
        parse = (f"Private Function {self.fid}_Parse(ByVal s As String) As Double()\n"
                 f"    Dim parts() As String, a() As Double, i As Long\n"
                 f"    parts = Split(s, \",\")\n"
                 f"    ReDim a(0 To UBound(parts))\n"
                 f"    For i = 0 To UBound(parts)\n"
                 f"        a(i) = Val(parts(i))\n"
                 f"    Next i\n"
                 f"    {self.fid}_Parse = a\n"
                 f"End Function")
        load = ""
        if self.loaders:
            load = (f"Private Sub {self.fid}_Load()\n    Dim s As String\n" + "\n".join(self.loaders)
                    + f"\n    {self.fid}_Loaded = True\nEnd Sub")
            self.decl.insert(0, f"Private {self.fid}_Loaded As Boolean")
        parts = [header, "Option Explicit", "\n".join(self.decl), function_code]
        if self.loaders:
            parts += [load, parse] + self.subs
        return "\n\n".join(p for p in parts if p) + "\n"


_ACT_VBA = {
    "tanh": "    If z > 20 Then\n        z = 1\n    ElseIf z < -20 Then\n        z = -1\n    Else\n        z = (Exp(2 * z) - 1) / (Exp(2 * z) + 1)\n    End If",
    "relu": "    If z < 0 Then z = 0",
    "logistic": "    If z < -700 Then\n        z = 0\n    Else\n        z = 1 / (1 + Exp(-z))\n    End If",
}


def export_vba(model, header_lines=()):
    fn = vba_name(model.output_name, "Output")
    fid = "m" + re.sub(r"[^A-Za-z0-9]", "", fn)[:20]
    ins = [vba_name(n, f"In{i+1}") for i, n in enumerate(model.input_names)]
    v = _VBA(fid)
    nz = len(model.pre)
    L = []
    L.append(f"Public Function {fn}({', '.join(f'ByVal {n} As Double' for n in ins)}) As Double")
    L.append(f"    ' Method: {model.method}")
    L.append(f"    Dim z({nz - 1}) As Double, y As Double")
    # features, scaled
    for j, f in enumerate(model.pre):
        raw = (ins[f[1]] if f[0] == "col" else f"({ins[f[1]]} / {ins[f[2]]})" if f[0] == "ratio"
               else f"({ins[f[1]]} / {_num(f[2])})")
        L.append(f"    z({j}) = ({raw} - {_num(model.x_mean[j])}) / {_num(model.x_std[j])}")
    body, extra = _vba_body(model.kind, model.payload, v, nz, fid, "")
    L += body
    L.append(f"    y = y * {_num(model.y_std)} + {_num(model.y_mean)}")
    if model.post is not None:
        L.append(f"    y = y * {ins[model.post[1]]}")
    L.append(f"    {fn} = y")
    L.append("End Function")
    header = "\n".join("' " + h for h in header_lines)
    return v.module(header, "\n".join(L) + ("\n\n" + "\n\n".join(extra) if extra else ""))


def _vba_body(kind, pl, v, nz, fid, tag):
    """Lines computing scaled output y from z(); may add helper functions."""
    L, extra = [], []
    load = [f"    If Not {fid}_Loaded Then {fid}_Load"]
    if kind == "poly":
        pw, c = pl["powers"].astype(int), pl["coef"]
        if len(c) <= 400:
            L.append(f"    y = {_num(c[0])}")
            for k in range(1, len(c)):
                if c[k] == 0:
                    continue
                fac = [f"z({i})" if e == 1 else f"z({i}) ^ {e}" for i, e in enumerate(pw[k]) if e > 0]
                L.append(f"    y = y + {_num(c[k])} * {' * '.join(fac)}")
        else:
            P_ = v.array(f"pw{tag}", pw); C_ = v.array(f"c{tag}", c)
            L += load + [f"    Dim k As Long, i As Long, t As Double", "    y = 0",
                         f"    For k = 0 To UBound({C_})", "        t = " + C_ + "(k)",
                         f"        For i = 0 To {nz - 1}",
                         f"            If {P_}(k * {nz} + i) > 0 Then t = t * z(i) ^ {P_}(k * {nz} + i)",
                         "        Next i", "        y = y + t", "    Next k"]
    elif kind == "tps":
        C_ = v.array(f"ctr{tag}", pl["centers"]); W_ = v.array(f"w{tag}", pl["w"])
        n = len(pl["w"])
        phi = {"thin_plate": "If r2 > 0 Then y = y + {w} * 0.5 * r2 * Log(r2)",
               "cubic": "y = y + {w} * r2 * Sqr(r2)", "linear": "y = y - {w} * Sqr(r2)"}[pl["kernel"]]
        L += load + ["    Dim i As Long, j As Long, r2 As Double, d As Double", "    y = 0",
                     f"    For i = 0 To {n - 1}", "        r2 = 0",
                     f"        For j = 0 To {nz - 1}", f"            d = z(j) - {C_}(i * {nz} + j)",
                     "            r2 = r2 + d * d", "        Next j",
                     "        " + phi.format(w=f"{W_}(i)"), "    Next i",
                     f"    y = y + {_num(pl['pcoef'][0])}"]
        L += [f"    y = y + {_num(pl['pcoef'][j + 1])} * z({j})" for j in range(nz)]
    elif kind == "gp":
        X_ = v.array(f"X{tag}", pl["X"]); A_ = v.array(f"a{tag}", pl["alpha"])
        n = len(pl["alpha"])
        kern = ("y = y + {a} * Exp(-0.5 * r2)" if pl["kernel"] == "RBF" else
                "y = y + {a} * (1 + 2.23606797749979 * Sqr(r2) + 1.66666666666667 * r2) * Exp(-2.23606797749979 * Sqr(r2))")
        L += load + ["    Dim i As Long, j As Long, r2 As Double, d As Double", "    y = 0",
                     f"    For i = 0 To {n - 1}", "        r2 = 0", f"        For j = 0 To {nz - 1}"]
        L += [f"            d = (z(j) - {X_}(i * {nz} + j)) / ls{tag}(j)"]
        L += ["            r2 = r2 + d * d", "        Next j", "        " + kern.format(a=f"{A_}(i)"),
              "    Next i", f"    y = y * {_num(pl['constant'])}"]
        ls_init = [f"    Dim ls{tag}({nz - 1}) As Double"] + [
            f"    ls{tag}({j}) = {_num(pl['length_scale'][j])}" for j in range(nz)]
        L[:0] = ls_init
    elif kind == "nn":
        act = pl["activation"]
        L += load + ["    Dim i As Long, j As Long, q As Long, z2 As Double, acc As Double"]
        L += ["    Dim h() As Double, hn() As Double", "    acc = 0"]
        for q, net in enumerate(pl["nets"]):
            L.append(f"    ' --- network {q + 1} ---")
            L.append(f"    ReDim h({nz - 1})")
            L.append(f"    For i = 0 To {nz - 1}: h(i) = z(i): Next i")
            for li, (W, b) in enumerate(zip(net["W"], net["b"])):
                Wv = v.array(f"n{q}W{li}{tag}", W); Bv = v.array(f"n{q}b{li}{tag}", b)
                nin, nout = W.shape
                last = li == len(net["W"]) - 1
                L += [f"    ReDim hn({nout - 1})", f"    For j = 0 To {nout - 1}",
                      f"        z2 = {Bv}(j)", f"        For i = 0 To {nin - 1}",
                      f"            z2 = z2 + h(i) * {Wv}(i * {nout} + j)", "        Next i"]
                if not last:
                    L += ["        hn(j) = " + f"{fid}_Act{tag}(z2)"]
                else:
                    L += ["        hn(j) = z2"]
                L += ["    Next j", "    h = hn"]
            L.append("    acc = acc + h(0)")
        L.append(f"    y = acc / {len(pl['nets'])}")
        extra.append(f"Private Function {fid}_Act{tag}(ByVal z As Double) As Double\n"
                     f"{_ACT_VBA[act]}\n    {fid}_Act{tag} = z\nEnd Function")
    elif kind == "svr":
        S_ = v.array(f"sv{tag}", pl["sv"]); D_ = v.array(f"d{tag}", pl["dual"])
        n = len(pl["dual"])
        L += load + ["    Dim i As Long, j As Long, r2 As Double, d As Double", "    y = 0",
                     f"    For i = 0 To {n - 1}", "        r2 = 0", f"        For j = 0 To {nz - 1}",
                     f"            d = z(j) - {S_}(i * {nz} + j)", "            r2 = r2 + d * d", "        Next j",
                     f"        y = y + {D_}(i) * Exp(-{_num(pl['gamma'])} * r2)", "    Next i",
                     f"    y = y + {_num(pl['b'])}"]
    elif kind == "gbr":
        F = v.array(f"f{tag}", pl["feat"]); T = v.array(f"t{tag}", pl["thr"])
        Lf = v.array(f"l{tag}", pl["left"]); R = v.array(f"r{tag}", pl["right"])
        V = v.array(f"v{tag}", pl["val"]); RT = v.array(f"rt{tag}", pl["roots"])
        L += load + ["    Dim t As Long, nd As Long, s As Double, zf(" + str(nz - 1) + ") As Double",
                     f"    For t = 0 To {nz - 1}: zf(t) = CDbl(CSng(z(t))): Next t", "    s = 0",
                     f"    For t = 0 To UBound({RT})", f"        nd = CLng({RT}(t))",
                     f"        Do While {Lf}(nd) <> -1",
                     f"            If zf(CLng({F}(nd))) <= {T}(nd) Then",
                     f"                nd = CLng({Lf}(nd))", "            Else",
                     f"                nd = CLng({R}(nd))", "            End If", "        Loop",
                     f"        s = s + {V}(nd)", "    Next t",
                     f"    y = {_num(pl['init'])} + {_num(pl['lr'])} * s"]
    elif kind == "ens":
        b1, e1 = _vba_body("tps", pl["tps"], v, nz, fid, "T")
        b2, e2 = _vba_body("gp", pl["gp"], v, nz, fid, "G")
        extra += e1 + e2
        sig = f"(z() As Double) As Double"
        extra.append(f"Private Function {fid}_PartT{sig}\n    Dim y As Double\n" + "\n".join(b1)
                     + f"\n    {fid}_PartT = y\nEnd Function")
        extra.append(f"Private Function {fid}_PartG{sig}\n    Dim y As Double\n" + "\n".join(b2)
                     + f"\n    {fid}_PartG = y\nEnd Function")
        L += [f"    y = 0.5 * ({fid}_PartT(z) + {fid}_PartG(z))"]
    return L, extra
