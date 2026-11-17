"""Static matplotlib figures for the benchmark and the Greitzer extension."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e6e5e0"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
        "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 2,
})


def ramp(n):
    idx = np.round(np.linspace(0, len(RAMP) - 1, n)).astype(int) if n > 1 else [6]
    return [RAMP[i] for i in idx]


# --------------------------------------------------------------------------
def benchmark_plots(res, summary, outdir, tag=""):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    labels = {"random5fold": "Random 5-fold (fill gaps in a map)",
              "speedline": "Hold out a whole speed line"}
    titles = {"flow": "Predict ACFM from Speed, Head, HNN",
              "eff": "Predict efficiency from Speed, ACFM, Head"}
    for task in ("flow", "eff"):
        r = res[res.task == task]
        order = (summary[(summary.task == task) & (summary.split == "speedline")]
                 .sort_values("median_mape", ascending=False).model.tolist())
        if not order:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(order) + 1.8), sharey=True)
        for ax, split in zip(axes, ("random5fold", "speedline")):
            rs = r[r.split == split]
            for i, m in enumerate(order):
                v = rs[rs.model == m].mape.dropna()
                if v.empty:
                    continue
                q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
                ax.plot([q1, q3], [i, i], color=BLUE, lw=2, alpha=0.45,
                        solid_capstyle="round")
                ax.plot(med, i, "o", ms=8, color=BLUE, mec=SURFACE, mew=2)
                vr = rs[(rs.model == m) & (rs.source == "ccp_petrobras")].mape.dropna()
                if not vr.empty:
                    ax.plot(vr.median(), i, "o", ms=9, mfc="none", mec=ORANGE, mew=2)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
            ax.set_title(labels[split], loc="left")
            ax.set_xlabel("Mean absolute % error per map (log scale)")
            ax.set_yticks(range(len(order)), order)
            ax.grid(axis="y", visible=False)
        n_maps = res.map_id.nunique()
        handles = [Line2D([], [], marker="o", ls="-", color=BLUE, ms=8, alpha=0.9,
                          label=f"All {n_maps} maps: median, bar = middle 50%"),
                   Line2D([], [], marker="o", ls="none", mfc="none", mec=ORANGE, mew=2,
                          ms=9, label="Real vendor maps (ccp): median")]
        fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
        fig.suptitle(titles[task], x=0.01, ha="left", fontweight="bold", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(outdir / f"benchmark_{task}{('_' + tag) if tag else ''}.png", dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------
def greitzer_plot(gm, g, map_id, path, max_lines=8, q_min_frac=-0.3):
    from .greitzer import mg_head

    L = gm.lines.sort_values("speed")
    if len(L) > max_lines:
        L = L.iloc[np.unique(np.round(np.linspace(0, len(L) - 1, max_lines)).astype(int))]
    cols = ramp(len(L))
    unit = "rpm" if (g.speed_units.iloc[0] == "rpm") else "% Nc"

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                  gridspec_kw=dict(width_ratios=[2.2, 1]))
    qmin_all = q_min_frac * L.Q_surge.max()
    ax.axvspan(qmin_all * 1.05, 0, color=GRID, alpha=0.5, lw=0)
    ax.axvline(0, color=MUTED, lw=1)

    for c, (_, p) in zip(cols, L.iterrows()):
        N = p.speed
        line = g[g.speed == N].sort_values("acfm")
        ax.plot(line.acfm, line["head"], "o", ms=5, color=c, mec=SURFACE, mew=1, zorder=3)
        # both sides drawn from the one any-speed model: gm.head(Q, N)
        qs = gm.params_at(N)["Q_surge"]
        q_st = np.linspace(qs, line.acfm.max(), 80)
        ax.plot(q_st, gm.head(q_st, N), "-", color=c, lw=2)
        q_mg = np.linspace(q_min_frac * qs, qs, 80, endpoint=False)
        ax.plot(q_mg, gm.head(q_mg, N), "--", color=c, lw=2)
        ax.annotate(f"{N:,.0f} {unit}", (line.acfm.max(), line["head"].iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=INK2, va="center")

    # surge line from the speed-smoothed model (any speed)
    ns = np.linspace(gm.lines.speed.min(), gm.lines.speed.max(), 40)
    sp = [gm.params_at(N) for N in ns]
    ax.plot([s["Q_surge"] for s in sp], [s["H_surge"] for s in sp], "-",
            color=ORANGE, lw=2, zorder=4)
    ax.plot(L.Q_surge, L.H_surge, "D", ms=6, color=ORANGE, mec=SURFACE, mew=1.5, zorder=5)

    ax.set_xlabel("Inlet flow (ACFM)")
    ax.set_ylabel("Polytropic head (ft·lbf/lbm)")
    ax.set_title(f"{map_id}: head–flow map with Moore–Greitzer post-surge branch", loc="left")
    ylo, yhi = ax.get_ylim()
    ax.text(qmin_all * 0.5, yhi * 0.98, "reverse flow", ha="center", va="top",
            color=INK2, fontsize=9)
    handles = [Line2D([], [], marker="o", ls="none", color=MUTED, label="Data (stable)"),
               Line2D([], [], ls="-", color=MUTED, label="Regression (stable side)"),
               Line2D([], [], ls="--", color=MUTED, label="Moore–Greitzer (post-surge)"),
               Line2D([], [], ls="-", marker="D", color=ORANGE, label="Surge line")]
    ax.legend(handles=handles, loc="lower left")

    # Greitzer shape vs speed: dimensionless, same 0-1 scale -> one axis is honest
    A = gm.lines.sort_values("speed")
    xs = np.linspace(A.speed_rel.min(), A.speed_rel.max(), 60)
    ps = [gm.params_at(x * gm.nref) for x in xs]
    for key, lab, c, curve in (
            ("shutoff_over_surge", "Shut-off head / surge head", BLUE,
             [p["a_shutoff"] / p["H_surge"] for p in ps]),
            ("W_over_Qs", "W / surge flow  (peak at 2W)", AQUA,
             [p["W_semiwidth"] / p["Q_surge"] for p in ps])):
        ax2.plot(xs, curve, "-", color=c, lw=2)
        ax2.plot(A.speed_rel, A[key], "o", ms=7, color=c, mec=SURFACE, mew=1.5, label=lab)
    ax2.set_ylim(0.3, 1.02)
    ax2.set_xlabel("Speed / max speed")
    ax2.set_ylabel("Ratio")
    ax2.set_title("Greitzer shape vs speed", loc="left")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def _pick_lines(gm, max_lines):
    L = gm.lines.sort_values("speed")
    if len(L) > max_lines:
        L = L.iloc[np.unique(np.round(np.linspace(0, len(L) - 1, max_lines)).astype(int))]
    return L


def compressor_map_plot(gm, g, map_id, path, max_lines=8, q_min_frac=-0.3, n_pred=8):
    """Pressure ratio vs mass flow, speed lines extended past surge (MG branch)."""
    L = _pick_lines(gm, max_lines)
    cols = ramp(len(L))
    unit = "rpm" if (g.speed_units.iloc[0] == "rpm") else "% Nc"
    fig, ax = plt.subplots(figsize=(13, 7.5))

    # efficiency islands over the stable region (curvilinear speed x flow grid)
    if gm.f_eff is not None:
        ns = np.linspace(gm.lines.speed.min(), gm.lines.speed.max(), 45)
        frac = np.linspace(0, 1, 45)
        M, P, E = (np.zeros((len(ns), len(frac))) for _ in range(3))
        for i, N in enumerate(ns):
            qs = gm.params_at(N)["Q_surge"]
            q = qs + frac * (gm.q_max(N) - qs)
            M[i], P[i], _, E[i] = gm.map_points(q, N)
        top = np.nanmax(E)
        levels = np.round(np.arange(top - 0.12, top, 0.02), 3)
        levels = levels[levels > np.nanmin(E)]
        if len(levels):
            cs = ax.contour(M, P, E, levels=levels, colors=MUTED, linewidths=0.9)
            ax.clabel(cs, fmt=lambda v: f"η {v * 100:.0f}%", fontsize=7, inline_spacing=2)

    m_all = []
    for c, (_, p) in zip(cols, L.iterrows()):
        N = p.speed
        line = g[g.speed == N].sort_values("acfm").dropna(subset=["mass", "pr"])
        prm = gm.params_at(N)
        qs = prm["Q_surge"]
        # stable side
        q_st = np.linspace(qs, line.acfm.max(), 80)
        m, pr, _, _ = gm.map_points(q_st, N)
        ax.plot(m, pr, "-", color=c, lw=2)
        # post-surge branch (dense) + the predicted points
        q_mg = np.linspace(q_min_frac * qs, qs, 120)
        m2, pr2, _, _ = gm.map_points(q_mg, N)
        ax.plot(m2, pr2, "--", color=c, lw=1.8)
        q_pts = np.linspace(q_min_frac * qs, qs, n_pred, endpoint=False)
        m3, pr3, _, _ = gm.map_points(q_pts, N)
        ax.plot(m3, pr3, "s", ms=6, mfc=SURFACE, mec=c, mew=1.8, zorder=4)
        ax.plot(line.mass, line.pr, "o", ms=5, color=c, mec=SURFACE, mew=1, zorder=3)
        ax.annotate(f"{N:,.0f} {unit}", (m[-1], pr[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=INK2, va="center")
        m_all += [m2.min(), m.max()]

    # surge line across all speeds
    ns = np.linspace(gm.lines.speed.min(), gm.lines.speed.max(), 50)
    sm, spr = [], []
    for N in ns:
        qs = gm.params_at(N)["Q_surge"]
        a, b, _, _ = gm.map_points([qs], N)
        sm.append(a[0]); spr.append(b[0])
    ax.plot(sm, spr, "-", color=ORANGE, lw=2.2, zorder=5)
    for _, p in L.iterrows():
        a, b, _, _ = gm.map_points([gm.params_at(p.speed)["Q_surge"]], p.speed)
        ax.plot(a, b, "D", ms=7, color=ORANGE, mec=SURFACE, mew=1.5, zorder=6)

    lo = min(m_all)
    ax.axvspan(lo * 1.05, 0, color=GRID, alpha=0.5, lw=0)
    ax.axvline(0, color=MUTED, lw=1)
    yhi = ax.get_ylim()[1]
    ax.text(lo * 0.5, yhi, "reverse flow", ha="center", va="top", color=INK2, fontsize=9)
    ax.text(sm[len(sm) // 2], spr[len(spr) // 2], "  surge line", color=INK2, fontsize=9,
            ha="left", va="top")

    ax.set_xlabel("Mass flow (lbm/min)")
    ax.set_ylabel("Pressure ratio")
    ax.set_title(f"{map_id}: compressor map, speed lines extended past surge "
                 "(Moore–Greitzer)", loc="left")
    handles = [Line2D([], [], marker="o", ls="none", color=MUTED, label="Data"),
               Line2D([], [], ls="-", color=MUTED, label="Fitted speed line (stable)"),
               Line2D([], [], ls="--", marker="s", mfc=SURFACE, mec=MUTED, mew=1.8,
                      color=MUTED, label="Predicted post-surge points"),
               Line2D([], [], ls="-", marker="D", color=ORANGE, label="Surge line"),
               Line2D([], [], ls="-", color=MUTED, lw=0.9, label="Polytropic efficiency")]
    ax.margins(y=0.06)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
