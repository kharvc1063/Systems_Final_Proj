"""The efficiency chart of the selected unit, above the transcript.

For each test-period record: the measured polytropic efficiency (dots), the range of the 8
ensemble methods' expected efficiency (shaded band) and their median (line). The data comes from
processed/predictions.parquet through data.predictions(), the same file and the same 8 methods
(data.ENSEMBLE) the tools use, so the chart and the answers always agree.

chart_data() is plain polars and is tested without matplotlib. matplotlib is not in uv.lock: it
is imported only when a chart is drawn, and the window says how to add it when it is missing.
"""
import gc
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime

import polars as pl

from copilot import data
from copilot import ui_theme as th

HEIGHT_PT = 135                # chart area height in points, so it scales with the display setting
GAP_DAYS = 3                   # records further apart than this are not joined by a line
FIGURE_DPI = 100               # matplotlib's TkAgg multiplies this by the Windows display scaling
NO_BASELINE = "No steady test records, so no baseline to compare"
PICK_UNIT = "Pick a unit on the left to see its test period"
NO_MATPLOTLIB = ("The chart needs matplotlib. Start the window with:\n"
                 "uv run --locked --with google-genai==3.4.0 --with matplotlib python -m copilot ui")


@dataclass
class ChartData:
    unit: str
    times: list[datetime]
    measured: list[float]      # percent
    low: list[float]           # lowest method, percent
    high: list[float]          # highest method, percent
    median: list[float]        # median of the methods, percent
    methods: int


def chart_data(unit: str) -> ChartData | None:
    """None when the unit has no predictions (unit D)."""
    p = data.predictions()
    members = [m for m in data.ENSEMBLE if m in set(p["method"].unique())]
    rows = p.filter((pl.col("unit") == unit) & pl.col("method").is_in(members))
    if rows.height == 0:
        return None
    per_time = (rows.group_by("timestamp")
                .agg(pl.col("measured_eff").first().alias("measured"),
                     pl.col("predicted_eff").min().alias("low"),
                     pl.col("predicted_eff").max().alias("high"),
                     pl.col("predicted_eff").median().alias("median"))
                .sort("timestamp"))

    def pct(col):
        return [v * 100.0 for v in per_time[col].to_list()]
    return ChartData(unit, [datetime.fromisoformat(t) for t in per_time["timestamp"].to_list()],
                     pct("measured"), pct("low"), pct("high"), pct("median"), len(members))


def with_gaps(times: list[datetime], *series: list[float]):
    """Inserts a break (NaN) wherever two records are more than GAP_DAYS apart, so the median line
    and the band are not drawn across weeks with no data. Returns (times, series...)."""
    out_t, out_s = [], [[] for _ in series]
    for i, t in enumerate(times):
        if i and (t - times[i - 1]).total_seconds() > GAP_DAYS * 86400:
            out_t.append(times[i - 1] + (t - times[i - 1]) / 2)
            for o in out_s:
                o.append(float("nan"))
        out_t.append(t)
        for o, values in zip(out_s, series):
            o.append(values[i])
    return (out_t, *out_s)


class ChartPane(tk.Frame):
    """A white card holding the chart, or a message (pick a unit, no baseline, no matplotlib)."""

    def __init__(self, parent):
        super().__init__(parent, bg=th.CARD, highlightthickness=1, highlightbackground=th.BORDER, highlightcolor=th.BORDER)
        self.title = tk.Label(self, text="Efficiency over the test period", font=th.BODY_BOLD, bg=th.CARD,
                              fg=th.TEXT, anchor="w")
        self.title.pack(fill=tk.X, padx=th.M, pady=(th.S + 2, 0))
        # fixed height: the transcript below gets the rest of the column
        self.body = tk.Frame(self, bg=th.CARD, height=self.winfo_pixels(f"{HEIGHT_PT}p"))
        self.body.pack(fill=tk.X, padx=th.S, pady=(0, th.XS))
        self.body.pack_propagate(False)
        self.unit: str | None = None
        self.message: str | None = None
        self.canvas = None
        self.show_message(PICK_UNIT)

    def _clear(self):
        for child in self.body.winfo_children():
            child.destroy()
        if self.canvas is not None:
            # the old figure holds a Tk image in a reference cycle: free it now, on the Tk thread
            self.canvas = self.figure = None
            gc.collect()
        self.canvas = None

    def show_message(self, text: str):
        self._clear()
        self.message = text
        tk.Label(self.body, text=text, font=th.BODY, bg=th.CARD, fg=th.MUTED,
                 justify="center").pack(fill=tk.BOTH, expand=True)

    def reset(self):
        self.unit = None
        self.title.configure(text="Efficiency over the test period")
        self.show_message(PICK_UNIT)

    def show_unit(self, unit: str):
        self.unit = unit
        self.title.configure(text=f"Unit {unit} · polytropic efficiency (%) over the test period")
        d = chart_data(unit)
        if d is None:
            self.show_message(NO_BASELINE)
            return
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.dates import DateFormatter, MonthLocator
            from matplotlib.figure import Figure
        except ImportError:
            self.show_message(NO_MATPLOTLIB)
            return
        self._clear()
        self.message = None
        fig = Figure(figsize=(6, 2), dpi=FIGURE_DPI, facecolor=th.CARD)   # resized to the widget
        ax = fig.add_subplot(111, facecolor=th.CARD)
        t, low, high, median = with_gaps(d.times, d.low, d.high, d.median)
        ax.fill_between(t, low, high, color=th.ACCENT, alpha=0.16, linewidth=0,
                        label=f"Range of {d.methods} methods")
        ax.plot(t, median, color=th.ACCENT, linewidth=1.4, label="Median method")
        ax.plot(d.times, d.measured, "o", color=th.TEXT, markersize=2.2, label="Measured")
        ax.xaxis.set_major_locator(MonthLocator())
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
        ax.tick_params(colors=th.MUTED, labelsize=8, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(th.BORDER)
        ax.grid(axis="y", color=th.BORDER, linewidth=0.8)
        ax.set_axisbelow(True)
        legend = ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0, 1.0),
                           borderaxespad=0.2, handlelength=1.2, handletextpad=0.4,
                           columnspacing=1.0)
        for text in legend.get_texts():
            text.set_color(th.MUTED)
        fig.subplots_adjust(left=0.055, right=0.99, top=0.84, bottom=0.15)
        self.canvas = FigureCanvasTkAgg(fig, master=self.body)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=th.CARD, highlightthickness=0)
        widget.pack(fill=tk.BOTH, expand=True)
        self.canvas.draw_idle()
        self.figure = fig
