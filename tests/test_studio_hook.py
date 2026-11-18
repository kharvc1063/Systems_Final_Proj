"""Tests for the Field Copilot hook in Regression_Studio.py.

    uv run --with pytest python -m pytest tests/ -v

Most tests read the Studio's source, so they need neither pandas nor matplotlib. The last one
builds the real Studio and runs only when those are installed:

    uv run --locked --with pytest --with pandas --with matplotlib python -m pytest tests/test_studio_hook.py -v
"""
import ast
import re
import time

import pytest

import common
from copilot import llm

STUDIO = common.ROOT / "Regression_Studio.py"
TREE = ast.parse(STUDIO.read_text(encoding="utf-8"))


def studio_method(name):
    cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "StudioGUI")
    return next((f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == name), None)


def test_open_copilot_method_imports_on_click():
    method = studio_method("open_copilot")
    assert method is not None
    imports = [n for n in ast.walk(method) if isinstance(n, ast.ImportFrom)]
    assert any(i.module == "copilot.ui_tk" and i.names[0].name == "open_copilot" for i in imports)


def test_no_copilot_import_at_startup():
    """The Studio must start even if copilot/ or google-genai is missing."""
    top = [n for n in TREE.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [getattr(n, "module", None) or n.names[0].name for n in top]
    assert not any(str(m).startswith("copilot") for m in names)


def test_button_calls_the_method():
    widgets = ast.unparse(studio_method("create_widgets"))
    assert re.search(r"Field Copilot.*command=self\.open_copilot", widgets)


def test_docs_use_the_same_sdk_pin():
    for doc in ("REGRESSION_STUDIO.md", "copilot/SETUP.md"):
        text = (common.ROOT / doc).read_text(encoding="utf-8")
        pins = set(re.findall(r"google-genai==[\d.]+", text))
        assert pins == {llm.SDK_PIN}, (doc, pins)


def test_real_studio_opens_the_copilot():
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    import tkinter as tk
    import tkinter.ttk  # noqa: F401  (tk.ttk below)
    import Regression_Studio
    from copilot import ui_tk
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk could not start: {e}")
    root.withdraw()
    try:
        app = Regression_Studio.StudioGUI(root)
        root.withdraw()
        studio_font = tk.ttk.Style(root).lookup("TButton", "font")
        app.open_copilot()
        window = ui_tk._windows[id(root)]
        # the copilot uses its own button style and leaves the Studio's alone
        assert tk.ttk.Style(root).lookup("TButton", "font") == studio_font
        assert window.ask_button.cget("style") == ui_tk.BUTTON
        window.win.withdraw()
        root.update()
        assert window.win.winfo_exists() and "Field Copilot" in window.win.title()
        app.open_copilot()                                   # second click: same window
        assert ui_tk._windows[id(root)] is window
    finally:
        ui_tk._windows.clear()
        root.destroy()
