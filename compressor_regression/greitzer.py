"""Moore-Greitzer extension of the head-flow map beyond surge.

Moore-Greitzer (1986) cubic compressor characteristic, written dimensionally
for one speed line (Q = ACFM, H = polytropic head):

    H_c(Q) = a + b * [1 + 1.5 (Q/W - 1) - 0.5 (Q/W - 1)^3]

    a  shut-off head (Q = 0), where the cubic has zero slope (its minimum)
    b  semi-height:  peak head = a + 2b at Q = 2W
    W  semi-width (flow)
    For Q < 0 the cubic rises again: the reverse-flow branch of the surge cycle.

How it is attached to the stable map
  * Stable side (Q >= Q_surge): fan-law thin-plate spline  H/N^2 = f(Q/N, N/Nref).
  * Unstable side (Q < Q_surge): MG cubic with head AND slope matched to the
    stable side at the surge point (C1-continuous), leaving one shape parameter:
      - slope-matched lines (dH/dQ < 0 at surge): r = W/Q_s in (1/3, r_hi).
        r < 1/2 puts the peak left of surge; r_hi keeps shut-off head
        a >= MIN_SHUTOFF * H_s (physical prior).
      - peak-at-surge lines (dH/dQ ~ 0 at surge, e.g. DATED maps whose surge
        criterion is dpsi/dphi = 0): W = Q_s/2, shape parameter b/H_s.
  * Shape parameter: k = shut-off head / surge head. Given k and C1 continuity,
    W and b follow uniquely, in both modes.
  * Joint fit across speeds (default): ONE k for the whole map, fitted to all
    speed lines at once (classic Greitzer/Gravdahl constant-shape assumption),
    so post-surge branches stay nested and never cross. `--k-mode linear` lets
    k drift with speed; `--independent` fits every line on its own.
  * Any speed: Q_s/N, W/N, b/N^2 are PCHIP-interpolated in N/Nref (exact at
    the tested lines, constant fan-law groups outside the range), and a, b are
    re-derived from C1 continuity, so the branch exists and joins smoothly at
    ANY speed.

Usage (from the apps folder):
  python -m compressor_regression.greitzer                      # showcase maps
  python -m compressor_regression.greitzer --maps ccp_normal_NG npss_ncp01
  python -m compressor_regression.greitzer --all --no-plots     # stats, all maps
  python -m compressor_regression.greitzer --export-excel       # stable + post-surge points
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, RBFInterpolator, make_smoothing_spline
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from .data import load_all, map_frame

OUT = Path(__file__).resolve().parent / "results" / "greitzer"
FLAT = 0.02        # |dH/dQ| * Q_s / H_s below this -> surge treated as the peak
MIN_SHUTOFF = 0.5  # shut-off head >= this * surge head (typical 0.5-0.95)
K_HI = 0.98       # shut-off head <= this * surge head (keeps a visible hump)
MAX_HUMP = 0.05   # MG peak head <= (1 + this) * surge head: surge occurs at/just past the peak
R_LO = 1 / 3 + 1e-4


def g(t):
    return 1.0 + 1.5 * t - 0.5 * t**3


def mg_head(Q, a, b, W):
    return a + b * g(np.asarray(Q, float) / W - 1.0)


def mg_slope(Q, a, b, W):
    t = np.asarray(Q, float) / W - 1.0
    return b * 1.5 * (1.0 - t**2) / W


def continuity_ab(Qs, Hs, s, W):
    """a, b such that the cubic matches head Hs and slope s at Qs."""
    ts = Qs / W - 1.0
    b = s * W / (1.5 * (1.0 - ts**2))
    return Hs - b * g(ts), b


# --------------------------------------------------------------------------
# one speed line
# --------------------------------------------------------------------------
class Line:
    """Stable data of one speed line + its surge-point state."""

    def __init__(self, Q, H, N=np.nan, n_rel=np.nan, Qs=None, Hs=None, s=None):
        o = np.argsort(Q)
        self.Q, self.H = np.asarray(Q, float)[o], np.asarray(H, float)[o]
        self.N, self.n_rel = N, n_rel
        if Qs is None:
            k = min(len(self.Q), max(4, len(self.Q) // 3))
            c = np.polyfit(self.Q[:k], self.H[:k], 2 if k >= 4 else 1)
            Qs, Hs = float(self.Q[0]), float(self.H[0])
            s = min(float(np.polyval(np.polyder(c), Qs)), 0.0)
        self.Qs, self.Hs, self.s = Qs, Hs, s
        span = max(self.Q[-1] - Qs, 1e-9)
        self.w = np.exp(-((self.Q - Qs) / (0.25 * span)) ** 2)   # near-surge weight
        self.flat = abs(s) * Qs / Hs < FLAT

    def _a_of_r(self, r):
        return continuity_ab(self.Qs, self.Hs, self.s, r * self.Qs)[0]

    # shape parameter k = shut-off head / surge head  ->  (a, b, W)
    def params(self, k):
        k = float(np.clip(k, MIN_SHUTOFF, K_HI))
        if self.flat:
            W = self.Qs / 2.0
            b = 0.5 * (1.0 - k) * self.Hs
            return k * self.Hs, b, W
        # a(r) falls monotonically from ~Hs (r -> 1/3) to -inf (r -> 1/2): bisect
        target = k * self.Hs
        lo, hi = R_LO, 0.5 - 1e-6
        if self._a_of_r(lo) <= target:
            r = lo
        else:
            for _ in range(80):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if self._a_of_r(m) >= target else (lo, m)
            r = lo
        W = r * self.Qs
        a, b = continuity_ab(self.Qs, self.Hs, self.s, W)
        if a + 2 * b > (1 + MAX_HUMP) * self.Hs:
            # Steep (e.g. choked transonic) line: matching its slope would need a
            # non-physical hump. Cap the peak, keep head continuity, accept a slope
            # break at surge:  a = k Hs, peak = (1+MAX_HUMP) Hs, solve g(t_s) for W.
            a = k * self.Hs
            b = 0.5 * ((1 + MAX_HUMP) * self.Hs - a)
            target_g = (self.Hs - a) / b                 # in (0, 2): t_s in (1, 2)
            lo_t, hi_t = 1.0, 2.0
            for _ in range(80):                          # g decreasing for t > 1
                m = 0.5 * (lo_t + hi_t)
                lo_t, hi_t = (m, hi_t) if g(m) > target_g else (lo_t, m)
            W = self.Qs / (1.0 + lo_t)
        return a, b, W

    def sse(self, k):
        a, b, W = self.params(k)
        return float(np.sum(self.w * (mg_head(self.Q, a, b, W) - self.H) ** 2)) / self.Hs**2

    def fit_independent(self):
        return minimize_scalar(self.sse, bounds=(MIN_SHUTOFF, K_HI), method="bounded").x

    def report(self, u):
        a, b, W = self.params(u)
        near = self.w > 0.3
        rmse = float(np.sqrt(np.mean((mg_head(self.Q[near], a, b, W) - self.H[near]) ** 2)))
        return dict(speed=self.N, speed_rel=self.n_rel, n_points=len(self.Q),
                    Q_surge=self.Qs, H_surge=self.Hs, slope_surge=self.s,
                    a_shutoff=a, b_semiheight=b, W_semiwidth=W, Q_peak=2 * W,
                    H_peak=a + 2 * b,
                    mode="peak-at-surge" if self.flat else "slope-matched",
                    W_over_Qs=W / self.Qs, shutoff_over_surge=a / self.Hs,
                    near_surge_rmse_pct=100 * rmse / self.Hs)


def fit_line(Q, H, Qs=None, Hs=None, s=None):
    """Independent MG fit of a single speed line (dict of parameters)."""
    ln = Line(Q, H, Qs=Qs, Hs=Hs, s=s)
    return ln.report(ln.fit_independent())


# --------------------------------------------------------------------------
# whole map
# --------------------------------------------------------------------------
class GreitzerMap:
    """Stable fan-law spline + C1-attached Moore-Greitzer branch, any speed."""

    def __init__(self, smoothing=None, independent=False, k_mode="constant"):
        # smoothing=None: automatic - light for dense curves, heavier for sparse test data
        # k_mode: "constant" = one shut-off/surge head ratio for the whole map
        #         (Greitzer/Gravdahl assumption; branches cannot cross),
        #         "linear"   = k varies logistic-linearly with speed.
        self.smoothing, self.independent, self.k_mode = smoothing, independent, k_mode

    # ---- stable-side head model: HNN = f(Q/N, N/Nref) ----
    def _xs(self, Q, N):
        return np.column_stack([(np.asarray(Q, float) / N - self.mx[0]) / self.sx[0],
                                (np.asarray(N, float) / self.nref - self.mx[1]) / self.sx[1]])

    def stable_head(self, Q, N):
        Q = np.atleast_1d(np.asarray(Q, float))
        N = np.broadcast_to(np.asarray(N, float), Q.shape)
        return (self.f(self._xs(Q, N)) * self.h_sd + self.h_mu) * N**2

    def _joint_k(self, lines):
        """k(n_rel) = MIN + (K_HI - MIN) * expit(c0 + c1 (n_rel - centre)), all lines."""
        ctr = float(np.mean([ln.n_rel for ln in lines]))
        lin = self.k_mode == "linear" and len(lines) >= 3
        kf = lambda c, nr: MIN_SHUTOFF + (K_HI - MIN_SHUTOFF) * expit(
            c[0] + (c[1] * (nr - ctr) if lin else 0.0))
        obj = lambda c: sum(ln.sse(kf(c, ln.n_rel)) for ln in lines)
        best = min((minimize(obj, x0, method="Nelder-Mead",
                             options=dict(xatol=1e-6, fatol=1e-12, maxiter=4000))
                    for x0 in ([0.0, 0.0], [-2.0, 0.0], [2.0, 0.0])),
                   key=lambda r: r.fun)
        c = best.x
        return lambda nr: float(kf(c, nr))

    def fit(self, g_map):
        d = g_map.dropna(subset=["acfm", "head", "speed"]).sort_values(["speed", "acfm"])
        n_lines = int((d.groupby("speed").size() >= 3).sum())
        if n_lines < 2:
            raise ValueError(f"The Greitzer extension needs at least 2 speed lines with 3 or more points; "
                             f"this map has {n_lines}.")
        self.nref = float(d.speed.max())
        S, Q, H = d.speed.to_numpy(), d.acfm.to_numpy(), d["head"].to_numpy()
        q_n, n_r = Q / S, S / self.nref
        self.mx = np.array([q_n.mean(), n_r.mean()])
        self.sx = np.array([q_n.std() or 1.0, n_r.std() or 1.0])
        hnn = H / S**2
        self.h_mu, self.h_sd = hnn.mean(), hnn.std() or 1.0
        sm = self.smoothing if self.smoothing is not None else (1e-4 if len(d) >= 60 else 3e-2)
        self.smoothing_used = sm
        self.f = RBFInterpolator(self._xs(Q, S), (hnn - self.h_mu) / self.h_sd,
                                 kernel="thin_plate_spline", smoothing=sm)

        lines = [Line(l.acfm.to_numpy(), l["head"].to_numpy(), N, N / self.nref)
                 for N, l in d.groupby("speed") if len(l) >= 3]
        k_ind = {id(ln): ln.fit_independent() for ln in lines}
        if self.independent:
            x = np.array([ln.n_rel for ln in lines])
            kv = np.array([k_ind[id(ln)] for ln in lines])
            pk = PchipInterpolator(x, kv) if len(x) > 1 else (lambda v: kv[0])
            self.k_fun = lambda nr: float(pk(nr))
        else:
            self.k_fun = self._joint_k(lines)
        rows = []
        for ln in lines:
            r = ln.report(self.k_fun(ln.n_rel))
            r["near_surge_rmse_pct_independent"] = ln.report(k_ind[id(ln)])["near_surge_rmse_pct"]
            rows.append(r)
        L = self.lines = pd.DataFrame(rows)
        L["W_over_N"] = L.W_semiwidth / L.speed
        L["a_over_N2"] = L.a_shutoff / L.speed**2
        L["b_over_N2"] = L.b_semiheight / L.speed**2
        L["Qs_over_N"] = L.Q_surge / L.speed

        x = L.speed_rel.to_numpy()
        self.speed_range = (x.min(), x.max())
        qs_n = L.Qs_over_N.to_numpy()
        if len(x) > 7:
            # dense model maps: surge flow is quantized by the flow grid -> smooth (GCV)
            self.qs_interp = make_smoothing_spline(x, qs_n)
        elif len(x) > 1:
            self.qs_interp = PchipInterpolator(x, qs_n)   # vendor data: exact at lines
        else:
            self.qs_interp = lambda v: qs_n[0]

        # ---- choke-side extent of each line (for drawing the map) ----
        qmax_n = d.groupby("speed").acfm.max().reindex(L.speed).to_numpy() / L.speed.to_numpy()
        self.qmax_interp = (PchipInterpolator(x, qmax_n) if len(x) > 1
                            else (lambda v: qmax_n[0]))

        # ---- thermo for the mass-flow / pressure-ratio map ----
        # mass = ACFM * rho_suction;  PR from polytropic head:
        #   PR = (1 + Hp / (m C))^m,  m = n/(n-1) = eta_p k/(k-1),  C = Z R T1 / M
        self.thermo = None
        if {"mass", "pr", "k_ideal", "zrt_m"}.issubset(d.columns):
            t = d.dropna(subset=["mass", "pr", "k_ideal", "zrt_m"])
            if len(t):
                self.thermo = dict(rho=float(np.median(t.mass / t.acfm)),
                                   k=float(t.k_ideal.median()), C=float(t.zrt_m.median()))
        e = d.dropna(subset=["eff"])
        self.f_eff = None
        if len(e) >= 5:
            self.f_eff = RBFInterpolator(self._xs(e.acfm.to_numpy(), e.speed.to_numpy()),
                                         e.eff.to_numpy(), kernel="thin_plate_spline",
                                         smoothing=1e-3 if len(e) >= 60 else 3e-2)
        return self

    # ---- efficiency, mass flow, pressure ratio ----
    def stable_eff(self, Q, N):
        Q = np.atleast_1d(np.asarray(Q, float))
        N = np.broadcast_to(np.asarray(N, float), Q.shape)
        return np.clip(self.f_eff(self._xs(Q, N)), 0.3, 0.95)

    def to_mass_pr(self, Q, H, eta):
        th = self.thermo
        m = np.asarray(eta, float) * th["k"] / (th["k"] - 1.0)
        with np.errstate(invalid="ignore"):   # H < 0 only beyond choke -> NaN
            pr = (1.0 + np.asarray(H, float) / (m * th["C"])) ** m
        return np.asarray(Q, float) * th["rho"], pr

    def map_points(self, Q, N):
        """(mass flow, PR, polytropic head, eff) for any flow, incl. post-surge.

        Post-surge: head from the MG branch; polytropic efficiency is frozen at
        its surge-point value only to convert head to pressure ratio there.
        """
        Q = np.atleast_1d(np.asarray(Q, float))
        p = self.params_at(N)
        H = self.head(Q, N)
        eta = self.stable_eff(np.maximum(Q, p["Q_surge"]), N)
        mass, pr = self.to_mass_pr(Q, H, eta)
        return mass, pr, H, eta

    def q_max(self, N):
        nr = float(np.clip(N / self.nref, *self.speed_range))
        return N * float(self.qmax_interp(nr))

    def params_at(self, N):
        """Surge point + MG parameters at any speed (C1 by construction).

        Q_s/N is PCHIP-interpolated (exact at tested lines); outside the tested
        range the fan-law group Q_s/N and the shut-off ratio k are held constant.
        """
        nr = float(np.clip(N / self.nref, *self.speed_range))
        Qs = N * float(self.qs_interp(nr))
        Hs = float(self.stable_head(Qs, N)[0])
        h = 0.01 * Qs
        s = min(float((self.stable_head(Qs + h, N)[0] - Hs) / h), 0.0)
        ln = Line(np.array([Qs, Qs + h]), np.array([Hs, Hs + s * h]), Qs=Qs, Hs=Hs, s=s)
        a, b, W = ln.params(self.k_fun(nr))
        return dict(speed=N, Q_surge=Qs, H_surge=Hs, slope_surge=s,
                    a_shutoff=a, b_semiheight=b, W_semiwidth=W)

    def head(self, Q, N):
        """Full-range head: stable spline right of surge, MG cubic left of it."""
        Q = np.atleast_1d(np.asarray(Q, float))
        p = self.params_at(N)
        H = self.stable_head(Q, N)
        left = Q < p["Q_surge"]
        H[left] = mg_head(Q[left], p["a_shutoff"], p["b_semiheight"], p["W_semiwidth"])
        return H

    def continuity_check(self, N):
        p = self.params_at(N)
        Qs, e = p["Q_surge"], 1e-4 * p["Q_surge"]
        hl, hr = self.head(Qs - e, N)[0], self.head(Qs + e, N)[0]
        sl = mg_slope(Qs, p["a_shutoff"], p["b_semiheight"], p["W_semiwidth"])
        return dict(jump_pct=100 * abs(hr - hl) / p["H_surge"],
                    slope_jump=abs(sl - p["slope_surge"]) * Qs / p["H_surge"])

    def crossing_check(self, n=40):
        """Worst % by which a higher-speed branch dips below a lower-speed one
        over the post-surge flow range (0 = speed lines never cross)."""
        ns = np.linspace(self.lines.speed.min(), self.lines.speed.max(), n)
        q = np.linspace(-0.3, 1.0, 200) * self.params_at(ns[0])["Q_surge"]
        H = np.array([self.head(q, N) for N in ns])
        dip = (H[:-1] - H[1:]) / H[1:] * 100
        return float(max(dip.max(), 0.0))

    def summary(self):
        L = self.lines
        cv = lambda s: float(s.std() / abs(s.mean())) if len(s) > 1 else np.nan
        chk = [self.continuity_check(N) for N in L.speed]
        return dict(n_lines=len(L),
                    modes="/".join(sorted(L["mode"].unique())),
                    median_near_surge_rmse_pct=float(L.near_surge_rmse_pct.median()),
                    median_near_surge_rmse_pct_independent=float(
                        L.near_surge_rmse_pct_independent.median()),
                    shutoff_over_surge_min=float(L.shutoff_over_surge.min()),
                    shutoff_over_surge_max=float(L.shutoff_over_surge.max()),
                    cv_W_over_N=cv(L.W_over_N), cv_a_over_N2=cv(L.a_over_N2),
                    max_head_jump_at_surge_pct=max(c["jump_pct"] for c in chk),
                    max_slope_jump_at_surge=max(c["slope_jump"] for c in chk),
                    max_branch_dip_pct=self.crossing_check())


def full_map_points(gm, speeds, q_min_frac=-0.3, n=60):
    """Sample head over stable + post-surge range for given speeds."""
    rows = []
    for N in speeds:
        p = gm.params_at(N)
        q_max = gm.lines.Q_surge.max() / gm.lines.speed.max() * N * 2.5
        for region, Q in (("post-surge (Moore-Greitzer)",
                           np.linspace(q_min_frac * p["Q_surge"], p["Q_surge"], n, endpoint=False)),
                          ("stable (regression)", np.linspace(p["Q_surge"], q_max, n))):
            for q, h in zip(Q, gm.head(Q, N)):
                row = dict(Speed=N, ACFM=q, Head_poly_ftlbf_lbm=h, HNN=h / N**2,
                           Region=region, Surge_ACFM=p["Q_surge"])
                if gm.thermo is not None and gm.f_eff is not None:
                    mm, pp, _, _ = gm.map_points([q], N)
                    row.update(Mass_lbm_min=mm[0], Pressure_Ratio=pp[0])
                rows.append(row)
    return pd.DataFrame(rows)


def surge_region_points(gm, q_min_frac=-0.3, n_pred=8):
    """Predicted post-surge points on every tested speed line (MG branch)."""
    rows = []
    for N in gm.lines.speed:
        qs = gm.params_at(N)["Q_surge"]
        q = np.append(np.linspace(q_min_frac * qs, qs, n_pred, endpoint=False), qs)
        m, pr, h, eta = gm.map_points(q, N)
        for i in range(len(q)):
            rows.append(dict(Speed=N, Point=i + 1,
                             Region="surge point" if i == len(q) - 1 else "post-surge (MG)",
                             ACFM=q[i], Mass_lbm_min=m[i], Pressure_Ratio=pr[i],
                             Head_poly_ftlbf_lbm=h[i], Eff_poly_used_for_PR=eta[i]))
    return pd.DataFrame(rows)


DEFAULT_MAPS = ["ccp_normal_NG", "ccp_lp_sec1_caso_a", "ccp_p78_main_N2", "npss_ncp01",
                "dated_g04_propane_T234_P6k", "dated_g08_air_T331_P42k"]


REAL_MAPS = ["nasa_stage35", "nasa_stage36", "nasa_stage37", "nasa_stage38", "nasa_rotor37"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--independent", action="store_true",
                    help="fit each speed line on its own (no cross-speed smoothing)")
    ap.add_argument("--data", choices=["maps", "real", "all"], default="maps")
    ap.add_argument("--k-mode", choices=["constant", "linear"], default="constant")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--export-excel", action="store_true")
    a = ap.parse_args(argv)

    df = load_all(a.data)
    ids = list(dict.fromkeys(df.map_id))
    default = REAL_MAPS if a.data == "real" else DEFAULT_MAPS
    maps = ids if a.all else [m for m in (a.maps or default) if m in ids]
    OUT.mkdir(parents=True, exist_ok=True)

    summ, xl = [], {}
    for mid in maps:
        g = map_frame(df, mid)
        try:
            gm = GreitzerMap(independent=a.independent, k_mode=a.k_mode).fit(g)
            s = gm.summary()
        except Exception as e:
            print(f"{mid}: FAILED {type(e).__name__}: {e}")
            continue
        s.update(map_id=mid, source=g.source.iloc[0])
        summ.append(s)
        if not a.all:
            gm.lines.to_csv(OUT / f"{mid}_speedline_params.csv", index=False)
        if not a.no_plots:
            from .plots import compressor_map_plot, greitzer_plot
            greitzer_plot(gm, g, mid, OUT / f"{mid}.png")
            if gm.thermo is not None and gm.f_eff is not None:
                compressor_map_plot(gm, g, mid, OUT / f"{mid}_compressor_map.png")
                surge_region_points(gm).to_csv(OUT / f"{mid}_surge_region_points.csv",
                                               index=False)
        if a.export_excel:
            xl[mid] = full_map_points(gm, gm.lines.speed.to_numpy())
        print(f"{mid:34s} lines={s['n_lines']:3d}  near-surge RMSE joint/indep="
              f"{s['median_near_surge_rmse_pct']:.2f}/{s['median_near_surge_rmse_pct_independent']:.2f}%  "
              f"shut-off/surge={s['shutoff_over_surge_min']:.2f}-{s['shutoff_over_surge_max']:.2f}  "
              f"C1 jump={s['max_head_jump_at_surge_pct']:.1e}%  worst crossing={s['max_branch_dip_pct']:.2f}%")

    pd.DataFrame(summ).to_csv(OUT / ("summary_all.csv" if a.all else "summary.csv"), index=False)
    if xl:
        with pd.ExcelWriter(OUT / "greitzer_extended_maps.xlsx", engine="openpyxl") as w:
            for mid, t in xl.items():
                t.to_excel(w, sheet_name=mid.replace("dated_", "")[:31], index=False)
    print("->", OUT)


if __name__ == "__main__":
    main()
