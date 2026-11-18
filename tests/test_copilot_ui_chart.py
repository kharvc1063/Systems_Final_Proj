"""Tests for copilot/ui_chart.py. chart_data needs only polars; the drawing tests run only when
matplotlib is in the run (uv run --with matplotlib ...) and are skipped otherwise.

    uv run --locked --with pytest --with matplotlib python -m pytest tests/ -v
"""
import importlib.util
import time
import tkinter as tk

import polars as pl
import pytest

from copilot import data, tools, ui_chart

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def test_chart_data_matches_the_tool_records():
    for unit in "ABCE":
        d = ui_chart.chart_data(unit)
        assert len(d.times) == tools.assess_unit(unit)["data"]["evidence"]["n"]
        assert d.methods == len(data.ENSEMBLE)
        assert all(lo <= med <= hi for lo, med, hi in zip(d.low, d.median, d.high))
        assert d.times == sorted(d.times)
    assert ui_chart.chart_data("D") is None


def test_chart_data_uses_only_the_ensemble_methods():
    d = ui_chart.chart_data("B")
    p = data.predictions().filter((pl.col("unit") == "B") & pl.col("method").is_in(data.ENSEMBLE))
    first = p.filter(pl.col("timestamp") == p["timestamp"].min())
    assert d.low[0] == pytest.approx(first["predicted_eff"].min() * 100)
    assert d.high[0] == pytest.approx(first["predicted_eff"].max() * 100)
    assert d.measured[0] == pytest.approx(first["measured_eff"][0] * 100)


@pytest.fixture
def root():
    for _ in range(3):
        try:
            r = tk.Tk()
            break
        except tk.TclError as e:
            error = e
            time.sleep(0.2)
    else:
        pytest.skip(f"Tk could not start: {error}")
    r.withdraw()
    yield r
    r.destroy()


def test_pane_messages_without_drawing(root):
    pane = ui_chart.ChartPane(root)
    assert pane.message == ui_chart.PICK_UNIT
    pane.show_unit("D")
    assert pane.message == ui_chart.NO_BASELINE and pane.canvas is None
    pane.reset()
    assert pane.message == ui_chart.PICK_UNIT and pane.unit is None


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not in this run")
def test_pane_draws_unit_b(root):
    pane = ui_chart.ChartPane(root)
    pane.pack()
    pane.show_unit("B")
    root.update()
    assert pane.message is None and pane.canvas is not None
    ax = pane.figure.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == \
        ["Range of 8 methods", "Median method", "Measured"]
    assert len(ax.lines[1].get_xdata()) == 174


def test_pane_without_matplotlib_says_how_to_add_it(root, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_mpl(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_mpl)
    pane = ui_chart.ChartPane(root)
    pane.show_unit("B")
    assert pane.message == ui_chart.NO_MATPLOTLIB and "--with matplotlib" in pane.message


def test_with_gaps_breaks_lines_across_missing_weeks():
    from datetime import datetime as dt
    times = [dt(2020, 8, 1), dt(2020, 8, 1, 12), dt(2020, 10, 5)]
    t, a = ui_chart.with_gaps(times, [1.0, 2.0, 3.0])
    assert len(t) == 4 and a[0] == 1.0 and a[1] == 2.0 and a[3] == 3.0 and a[2] != a[2]   # NaN
    assert t[1] < t[2] < t[3]
    t2, b = ui_chart.with_gaps(times[:2], [1.0, 2.0])
    assert t2 == times[:2] and b == [1.0, 2.0]                                            # no gap
