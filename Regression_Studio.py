"""
Regression Studio - Regression_Tool.py, extended to every method in the
compressor-map study (polynomial, fan-law, spline, Gaussian process, neural
net, SVR, gradient boosting, ensemble), with live iterations, VBA export for
every method, Excel verification, built-in compressor datasets and the
Moore-Greitzer surge extension.

Run:  python Regression_Studio.py
"""
import ast
import datetime
import os
import pickle
import queue
import sys
import tempfile
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compressor_regression.studio_models import (METHODS, Control, Trainer, defaults,  # noqa: E402
                                                 export_vba, metrics, vba_name)

PRIMARY = "#8A00E5"
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#898781"

def fmt(v, spec=".4f"):
    try:
        return "n/a" if v is None or not np.isfinite(v) else format(v, spec)
    except TypeError:
        return str(v)


GROUPS = {  # source -> label in the Data Source dropdown
    "ccp_petrobras": "Built-in: Vendor curves (Petrobras, real)",
    "nasa_tp1337": "Built-in: NASA axial tests (real)",
    "nasa_rotor37_suder": "Built-in: NASA axial tests (real)",
    "petrobras_field": "Built-in: Field units (Petrobras, real)",
    "dated_zenodo": "Built-in: DATED model maps (simulated)",
    "pycycle_nasa": "Built-in: NASA NCP01 map (generic)",
}
DISPLAY = {"speed": "Speed", "acfm": "ACFM", "head": "Head_poly", "hnn": "HNN", "eff": "Eff_poly",
           "mass": "Mass_lbm_min", "pr": "Pressure_Ratio"}
PRESETS = {
    "Flow: Speed, Head, HNN -> ACFM": (["Speed", "Head_poly", "HNN"], "ACFM"),
    "Efficiency: Speed, ACFM, Head -> Eff": (["Speed", "ACFM", "Head_poly"], "Eff_poly"),
    "Custom": None,
}
KEYWORDS = {"Speed": ["speed", "rpm"], "Head_poly": ["head"], "HNN": ["hnn"],
            "ACFM": ["acfm", "flow"], "Eff_poly": ["eff"]}


class StudioGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Regression Studio")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.username = os.environ.get("USERNAME", "User")
        self.file_path = ""
        self.data = None
        self.builtin = None              # full built-in table (lazy)
        self.model = None
        self.vba_function = None
        self.trainer = None
        self.control = None
        self.events = queue.Queue()
        self.running = False
        self.iteration_errors = []       # (it, train_max, test_max, objective)
        self.split = None                # (X, y, Xt, yt, input_cols, output_col, row index)
        self.param_vars = {}
        self.mode_selection = tk.StringVar(value="Simple")
        self.graph_windows = {}
        self.start_time = None
        self.line_key = None
        self.data_extra = None

        self.create_widgets()
        self.root.after(100, self.poll_events)

    def on_closing(self):
        if self.control:
            self.control.stop = True
        self.root.quit()
        self.root.destroy()

    # =====================================================================
    # layout
    # =====================================================================
    def create_widgets(self):
        style = ttk.Style()
        style.configure("TButton", font=("Helvetica", 11))
        style.configure("Accent.TButton", font=("Helvetica", 11, "bold"))

        main = tk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # right column of buttons (same groups as Regression_Tool.py)
        buttons = tk.Frame(main)
        buttons.pack(side=tk.RIGHT, fill=tk.Y)

        left = tk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        top = tk.Frame(left)
        top.pack(fill=tk.X)
        tk.Label(top, text="Regression Studio", font=("Segoe UI", 16, "bold"), fg=PRIMARY).pack(side=tk.LEFT)
        right_top = tk.Frame(top)
        right_top.pack(side=tk.RIGHT)
        ttk.Button(right_top, text="❔ How to Use", command=self.show_instructions).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Button(right_top, text="💬 Field Copilot", command=self.open_copilot).pack(side=tk.LEFT, padx=(0, 15))
        tk.Label(right_top, text="Print Interval:").pack(side=tk.LEFT)
        self.print_interval_entry = tk.Entry(right_top, width=5)
        self.print_interval_entry.insert(0, "10")
        self.print_interval_entry.pack(side=tk.LEFT, padx=5)

        # ---- data source ----
        src = tk.LabelFrame(left, text="Data", padx=8, pady=6)
        src.pack(fill=tk.X, pady=(8, 4))
        row = tk.Frame(src); row.pack(fill=tk.X, pady=2)
        tk.Label(row, text="Data Source:", width=16, anchor="w").pack(side=tk.LEFT)
        self.source_combobox = ttk.Combobox(row, state="readonly", width=42,
                                            values=["Excel file"] + sorted(set(GROUPS.values())))
        self.source_combobox.set("Excel file")
        self.source_combobox.pack(side=tk.LEFT, padx=5)
        self.source_combobox.bind("<<ComboboxSelected>>", self.on_source)

        row = tk.Frame(src); row.pack(fill=tk.X, pady=2)
        tk.Label(row, text="Excel File:", width=16, anchor="w").pack(side=tk.LEFT)
        self.file_entry = tk.Entry(row, width=60)
        self.file_entry.pack(side=tk.LEFT, padx=5)
        self.file_button = ttk.Button(row, text="Browse", command=self.browse_file)
        self.file_button.pack(side=tk.LEFT, padx=5)

        row = tk.Frame(src); row.pack(fill=tk.X, pady=2)
        self.sheet_label = tk.Label(row, text="Select Sheet:", width=16, anchor="w")
        self.sheet_label.pack(side=tk.LEFT)
        self.sheet_combobox = ttk.Combobox(row, state="readonly", width=42)
        self.sheet_combobox.pack(side=tk.LEFT, padx=5)
        self.sheet_combobox.bind("<<ComboboxSelected>>", self.load_columns)
        tk.Label(row, text="Preset:").pack(side=tk.LEFT, padx=(15, 2))
        self.preset_combobox = ttk.Combobox(row, state="readonly", width=36, values=list(PRESETS))
        self.preset_combobox.set("Flow: Speed, Head, HNN -> ACFM")
        self.preset_combobox.pack(side=tk.LEFT, padx=5)
        self.preset_combobox.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())
        self.data_info = tk.Label(src, text="No data loaded", fg="#666666", anchor="w")
        self.data_info.pack(fill=tk.X)

        # ---- columns ----
        cols = tk.LabelFrame(left, text="Columns", padx=8, pady=6)
        cols.pack(fill=tk.X, pady=4)
        row = tk.Frame(cols); row.pack(fill=tk.X, pady=2)
        tk.Label(row, text="Input Columns:", width=16, anchor="w").pack(side=tk.LEFT)
        self.input_boxes = []
        for i in range(6):
            cb = ttk.Combobox(row, state="readonly", width=14)
            cb.pack(side=tk.LEFT, padx=3)
            self.input_boxes.append(cb)
        row = tk.Frame(cols); row.pack(fill=tk.X, pady=2)
        tk.Label(row, text="Output Column:", width=16, anchor="w").pack(side=tk.LEFT)
        self.output_combobox = ttk.Combobox(row, state="readonly", width=14)
        self.output_combobox.pack(side=tk.LEFT, padx=3)
        tk.Label(row, text="(inputs 4-6 optional · blank = unused)", fg="#666666").pack(side=tk.LEFT, padx=8)

        # ---- method + parameters ----
        meth = tk.LabelFrame(left, text="Method", padx=8, pady=6)
        meth.pack(fill=tk.X, pady=4)
        row = tk.Frame(meth); row.pack(fill=tk.X, pady=2)
        tk.Label(row, text="Regression Method:", width=16, anchor="w").pack(side=tk.LEFT)
        self.method_combobox = ttk.Combobox(row, state="readonly", width=36, values=list(METHODS))
        self.method_combobox.set("Polynomial (least squares)")
        self.method_combobox.pack(side=tk.LEFT, padx=5)
        self.method_combobox.bind("<<ComboboxSelected>>", lambda e: self.build_param_panel())
        ttk.Button(row, text="Reset parameters", command=self.build_param_panel).pack(side=tk.LEFT, padx=8)
        self.param_frame = tk.Frame(meth)
        self.param_frame.pack(fill=tk.X, pady=4)
        self.build_param_panel()

        # ---- mode ----
        mode = tk.Frame(left)
        mode.pack(fill=tk.X, pady=4)
        tk.Label(mode, text="Regression Mode:", width=16, anchor="w").pack(side=tk.LEFT)
        for txt, val in (("Simple", "Simple"), ("Rigorous (15% test)", "Rigorous"),
                         ("Hold out speed line", "Speedline")):
            tk.Radiobutton(mode, text=txt, variable=self.mode_selection, value=val,
                           command=self.on_mode).pack(side=tk.LEFT, padx=6)
        self.line_combobox = ttk.Combobox(mode, state="disabled", width=14)
        self.line_combobox.pack(side=tk.LEFT, padx=4)
        tk.Label(mode, text="(speed line = test set; the model never sees it)", fg="#666666").pack(side=tk.LEFT)

        # ---- output + code ----
        status = tk.Frame(left)
        status.pack(fill=tk.X)
        self.status_label = tk.Label(status, text="Ready", anchor="w", fg="#444444")
        self.status_label.pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=200)
        self.progress.pack(side=tk.RIGHT)

        panes = tk.PanedWindow(left, orient=tk.VERTICAL, sashwidth=6)
        panes.pack(fill=tk.BOTH, expand=True, pady=4)
        f1 = tk.Frame(panes); f2 = tk.Frame(panes)
        self.output_text = tk.Text(f1, height=10, width=80, font=("Consolas", 9))
        sb1 = ttk.Scrollbar(f1, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=sb1.set)
        sb1.pack(side=tk.RIGHT, fill=tk.Y); self.output_text.pack(fill=tk.BOTH, expand=True)
        self.code_text = tk.Text(f2, height=10, width=80, font=("Consolas", 9))
        sb2 = ttk.Scrollbar(f2, command=self.code_text.yview)
        self.code_text.configure(yscrollcommand=sb2.set)
        sb2.pack(side=tk.RIGHT, fill=tk.Y); self.code_text.pack(fill=tk.BOTH, expand=True)
        panes.add(f1); panes.add(f2)

        # ---- button groups ----
        def group(title):
            fr = tk.LabelFrame(buttons, text=title, padx=10, pady=6)
            fr.pack(fill=tk.X, padx=10, pady=(4, 6))
            return fr

        def btn(fr, text, cmd, style="TButton"):
            b = ttk.Button(fr, text=text, command=cmd, style=style)
            b.pack(fill=tk.X, padx=6, pady=3)
            return b

        g = group("Iteration Control")
        self.run_button = btn(g, "Run Regression", self.run_regression_thread, "Accent.TButton")
        self.pause_button = btn(g, "Pause Regression", self.pause_regression_func)
        btn(g, "Stop Regression", self.stop_iterations_func)
        g = group("Code Control")
        btn(g, "Clear", self.clear_data)
        btn(g, "Feed Code", self.feed_code)
        btn(g, "Save Code", self.save_code)
        btn(g, "Verify in Excel", self.verify_in_excel)
        btn(g, "SA & MA", self.surge_adjust)
        g = group("Graph Control")
        btn(g, "Error Percentage", self.view_iterations_graph)
        btn(g, "Prediction Fit", self.view_prediction_fit)
        btn(g, "Map View", self.view_map)
        g = group("Compressor")
        btn(g, "Greitzer Extension", self.greitzer_window)
        g = group("Save/Load Control")
        btn(g, "Save Regression File", self.save_regression)
        btn(g, "Load Regression File", self.load_regression)
        btn(g, "Open Excel File", self.open_excel_file)

    # ---------------------------------------------------------------------
    def build_param_panel(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        spec = METHODS[self.method_combobox.get()]["params"]
        for i, p in enumerate(spec):
            r, c = divmod(i, 2)
            cell = tk.Frame(self.param_frame)
            cell.grid(row=r, column=c, sticky="w", padx=(0, 30), pady=2)
            tk.Label(cell, text=p["label"] + ":", width=22, anchor="w").pack(side=tk.LEFT)
            if p["kind"] in ("int", "float", "log"):
                val = tk.StringVar()
                lab = tk.Label(cell, textvariable=val, width=9, anchor="w", fg=PRIMARY)
                if p["kind"] == "log":
                    lo, hi = np.log10(p["lo"]), np.log10(p["hi"])
                    pos = tk.DoubleVar(value=np.log10(p["default"]))
                    conv = lambda x: float(10 ** float(x))
                else:
                    lo, hi = p["lo"], p["hi"]
                    pos = tk.DoubleVar(value=p["default"])
                    conv = (lambda x: int(round(float(x)))) if p["kind"] == "int" else (lambda x: round(float(x), 3))

                def upd(x, conv=conv, val=val, kind=p["kind"]):
                    v = conv(x)
                    val.set(f"{v:.3g}" if kind == "log" else str(v))
                scale = ttk.Scale(cell, from_=lo, to=hi, variable=pos, length=180, command=upd)
                scale.pack(side=tk.LEFT)
                lab.pack(side=tk.LEFT, padx=4)
                upd(pos.get())
                self.param_vars[p["name"]] = (lambda pos=pos, conv=conv: conv(pos.get()))
            elif p["kind"] == "choice":
                var = tk.StringVar(value=p["default"])
                ttk.Combobox(cell, state="readonly", values=p["choices"], textvariable=var,
                             width=14).pack(side=tk.LEFT)
                self.param_vars[p["name"]] = var.get
            elif p["kind"] == "bool":
                var = tk.BooleanVar(value=p["default"])
                ttk.Checkbutton(cell, variable=var).pack(side=tk.LEFT)
                self.param_vars[p["name"]] = var.get
            if p.get("help"):
                tk.Label(cell, text=p["help"], fg="#888888", font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=4)

    def current_params(self):
        return {k: f() for k, f in self.param_vars.items()}

    def set_params(self, params):
        """Rebuild the parameter panel with saved values (used by Load Regression File)."""
        spec = METHODS[self.method_combobox.get()]["params"]
        saved = {p["name"]: p["default"] for p in spec}
        try:
            for p in spec:
                if p["name"] in params:
                    p["default"] = params[p["name"]]
            self.build_param_panel()
        finally:
            for p in spec:
                p["default"] = saved[p["name"]]

    def on_mode(self):
        self.line_combobox.configure(state="readonly" if self.mode_selection.get() == "Speedline" else "disabled")
        self.refresh_lines()

    # =====================================================================
    # data
    # =====================================================================
    def on_source(self, event=None):
        src = self.source_combobox.get()
        self.sheet_combobox.set("")
        if src == "Excel file":
            self.sheet_label.config(text="Select Sheet:")
            self.file_button.state(["!disabled"])
            self.sheet_combobox["values"] = self._sheet_names() if self.file_path else []
            return
        self.file_button.state(["disabled"])
        self.sheet_label.config(text="Select Map:")
        b = self.load_builtin()
        maps = sorted(b[b.group == src].map_id.unique())
        self.sheet_combobox["values"] = maps
        if maps:
            pick = "ccp_normal_NG" if "ccp_normal_NG" in maps else maps[0]
            self.sheet_combobox.set(pick)
            self.load_columns()

    def load_builtin(self):
        if self.builtin is None:
            self.status("Loading built-in compressor datasets ...")
            from compressor_regression.data import load_all
            b = load_all("all")
            b["group"] = b.source.map(GROUPS)
            self.builtin = b
            self.status("Ready")
        return self.builtin

    def browse_file(self):
        path = filedialog.askopenfilename(filetypes=[("Excel files", "*.xlsx *.xlsm *.xls")])
        if not path:
            return
        self.file_path = path
        self.file_entry.delete(0, tk.END)
        self.file_entry.insert(0, path)
        self.source_combobox.set("Excel file")
        self.on_source()

    def _sheet_names(self):
        try:
            return pd.ExcelFile(self.file_path).sheet_names
        except Exception as e:
            messagebox.showerror("Error", f"Cannot read workbook: {e}")
            return []

    def load_columns(self, event=None):
        name = self.sheet_combobox.get()
        if not name:
            return
        src = self.source_combobox.get()
        if src == "Excel file":
            self.data = pd.read_excel(self.file_path, sheet_name=name)
            self.line_key = None
            self.data_extra = None
            info = f"{len(self.data)} rows from {os.path.basename(self.file_path)} / {name}"
        else:
            b = self.load_builtin()
            g = b[b.map_id == name].sort_values(["speed", "acfm"])
            d = g.rename(columns=DISPLAY)
            keep = list(DISPLAY.values())
            self.data = d[keep].reset_index(drop=True)
            self.data_extra = g.reset_index(drop=True)          # thermo cols for Greitzer
            self.line_key = g.line_id.to_numpy()
            fl = g.fluid.iloc[0] if "fluid" in g else ""
            info = (f"{len(self.data)} points · {g.speed.nunique()} speeds · {fl} · "
                    "polytropic head ft·lbf/lbm, ACFM, mass lbm/min")
        cols = [""] + self.data.columns.tolist()
        for cb in self.input_boxes:
            cb["values"] = cols
        self.output_combobox["values"] = cols[1:]
        self.data_info.config(text=info)
        self.apply_preset()
        self.refresh_lines()

    def apply_preset(self):
        if self.data is None:
            return
        pre = PRESETS.get(self.preset_combobox.get())
        if pre is None:
            return
        ins, out = pre
        cols = self.data.columns.tolist()

        def find(name):
            if name in cols:
                return name
            for c in cols:
                if any(k == str(c).lower() or str(c).lower().startswith(k) for k in KEYWORDS[name]):
                    return c
            return ""
        for cb in self.input_boxes:
            cb.set("")
        for cb, n in zip(self.input_boxes, ins):
            cb.set(find(n))
        self.output_combobox.set(find(out))

    def refresh_lines(self):
        if self.data is None or self.mode_selection.get() != "Speedline":
            return
        keys = self.line_keys()
        if keys is None:
            self.line_combobox["values"] = []
            return
        u = sorted(pd.unique(keys))
        self.line_combobox["values"] = [f"{k:g}" for k in u]
        if u:
            inner = u[1:-1] or u
            cnt = pd.Series(keys).value_counts()
            self.line_combobox.set(f"{max(inner, key=lambda k: cnt.get(k, 0)):g}")

    def line_keys(self):
        if self.line_key is not None:
            return self.line_key
        sp = self.input_boxes[0].get()
        return None if not sp else self.data[sp].round(6).to_numpy()

    def selected_columns(self):
        ins = [cb.get() for cb in self.input_boxes if cb.get()]
        return ins, self.output_combobox.get()

    def roles(self, ins):
        preset = self.preset_combobox.get()
        if preset.startswith("Flow") and len(ins) >= 3:
            return dict(task="flow", speed=0, hnn=2)
        if preset.startswith("Efficiency") and len(ins) >= 3:
            return dict(task="eff", speed=0, flow=1)
        return {}

    # =====================================================================
    # run
    # =====================================================================
    def status(self, msg):
        self.status_label.config(text=msg)
        self.root.update_idletasks()

    def log(self, msg):
        self.output_text.insert(tk.END, msg + "\n")
        self.output_text.see(tk.END)

    def run_regression_thread(self):
        if self.running:
            messagebox.showinfo("Running", "A regression is already running.")
            return
        if self.data is None:
            messagebox.showerror("Error", "Load data first (Excel file or a built-in map).")
            return
        ins, out = self.selected_columns()
        if len(ins) < 2 or not out:
            messagebox.showerror("Error", "Please select at least two input columns and one output column.")
            return
        d = self.data[ins + [out]].apply(pd.to_numeric, errors="coerce")
        ok = d.notna().all(axis=1).to_numpy()
        X, y = d[ins].to_numpy()[ok], d[out].to_numpy()[ok]
        mode = self.mode_selection.get()
        rng = np.random.default_rng(0)
        if mode == "Simple":
            te = np.zeros(len(y), bool)
        elif mode == "Rigorous":
            te = np.zeros(len(y), bool)
            te[rng.choice(len(y), max(1, int(round(0.15 * len(y)))), replace=False)] = True
        else:
            keys = self.line_keys()
            if keys is None or not self.line_combobox.get():
                messagebox.showerror("Error", "Pick the speed line to hold out.")
                return
            keys = np.asarray(keys)[ok]
            te = np.isclose(keys, float(self.line_combobox.get()), rtol=1e-6, atol=1e-9)
            if te.all() or not te.any():
                messagebox.showerror("Error", "That speed line leaves no training or test data.")
                return
        self.split = (X[~te], y[~te], X[te], y[te], ins, out, np.where(ok)[0], te)
        method = self.method_combobox.get()
        params = self.current_params()
        self.iteration_errors = []
        self.iter_marks = []
        self._last_label = ""
        self.model = None
        self.control = Control()
        self.trainer = Trainer(method, params, X[~te], y[~te], ins, out, X[te], y[te],
                               roles=self.roles(ins), on_event=self.events.put, control=self.control)
        self.start_time = datetime.datetime.now()
        self.log("=" * 90)
        self.log(f"{method} | {', '.join(ins)} -> {out} | mode {mode} | train {(~te).sum()} pts, "
                 f"test {te.sum()} pts")
        self.log("Parameters: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in params.items()))
        self.running = True
        self.progress.start(12)
        self.status(f"Running {method} ...")
        self.pause_button.config(text="Pause Regression")

        def work():
            try:
                m = self.trainer.fit()
                self.events.put(dict(type="done", model=m))
            except Exception as e:
                self.events.put(dict(type="error", msg=f"{e}", tb=traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def poll_events(self):
        try:
            interval = max(1, int(self.print_interval_entry.get()))
        except ValueError:
            interval = 10
        n = 0
        while n < 500:
            try:
                e = self.events.get_nowait()
            except queue.Empty:
                break
            n += 1
            t = e["type"]
            if t == "log":
                self.log("   " + e["msg"])
            elif t == "iter":
                tr, ts = e.get("train"), e.get("test")
                self.iteration_errors.append((e["it"], tr["max_pct"] if tr else np.nan,
                                              ts["max_pct"] if ts else np.nan, e.get("objective")))
                lab = e.get("label") or ""
                if lab.startswith("net ") and lab != getattr(self, "_last_label", ""):
                    self.iter_marks.append((e["it"], lab.replace(" loss", "")))
                self._last_label = lab
                if e["it"] % interval == 0 or e.get("label") in ("exact solve", "final", "solve",
                                                                 "closed-form solve"):
                    if tr:
                        line = (f" Iter {e['it']}:  R²(train)={fmt(tr['r2'])}   MSE(train)={fmt(tr['mse'], '.4g')}   "
                                f"MaxErr(train)={fmt(tr['max_pct'], '.3f')}%")
                        if ts:
                            line += f"   R²(test)={fmt(ts['r2'])}   MaxErr(test)={fmt(ts['max_pct'], '.3f')}%"
                    else:
                        line = f" Iter {e['it']}:  {e.get('label') or 'objective'} = {e['objective']:.6g}"
                    if e.get("label") and tr:
                        line += f"   [{e['label']}]"
                    self.log(line)
            elif t == "done":
                self.finish(e["model"])
            elif t == "error":
                self.running = False
                self.progress.stop()
                self.status("Error")
                self.log("ERROR: " + e["msg"])
                messagebox.showerror("Error", e["msg"])
        if n:
            self.refresh_graphs()
        self.root.after(100, self.poll_events)

    def finish(self, model):
        self.running = False
        self.progress.stop()
        self.model = model
        tr = model.info["train"]; ts = model.info.get("test")
        self.log(f"Finished in {model.info['seconds']:.1f} s")
        self.log(f"  Train: R²={fmt(tr['r2'], '.5f')}  MSE={fmt(tr['mse'], '.5g')}  Mean err={fmt(tr['mean_pct'], '.3f')}%  "
                 f"Max err={fmt(tr['max_pct'], '.3f')}%")
        if ts:
            self.log(f"  Test : R²={fmt(ts['r2'], '.5f')}  MSE={fmt(ts['mse'], '.5g')}  Mean err={fmt(ts['mean_pct'], '.3f')}%  "
                     f"Max err={fmt(ts['max_pct'], '.3f')}%" + ("   (R² needs 2+ test points)" if not np.isfinite(ts['r2']) else ""))
        if "export_check_max_abs_scaled" in model.info:
            self.log(f"  Export check (VBA numbers vs fitted estimator): "
                     f"max diff {model.info['export_check_max_abs_scaled']:.1e}")
        if model.kind == "poly" and "terms" in model.info and len(model.payload["coef"]) <= 60:
            eq = f"{self.split[5]}_scaled = {model.payload['coef'][0]:.6g}"
            for c, t in zip(model.payload["coef"][1:], model.info["terms"][1:]):
                eq += f" + ({c:.6g}*{t})"
            self.log("Equation (z = scaled inputs):\n" + eq)
        self.generate_vba(model)
        self.status(f"Done: {model.method}")
        self.refresh_graphs()

    def generate_vba(self, model, snapshot=False):
        tr = model.info.get("train") or metrics(self.split[1], model.predict(self.split[0]))
        ts = model.info.get("test")
        X = self.split[0]
        rng = "; ".join(f"{n}: {X[:, i].min():.6g} to {X[:, i].max():.6g}" for i, n in enumerate(model.input_names))
        end = datetime.datetime.now()
        head = [f"Run By : {self.username}",
                f"Method : {model.method}" + ("  (SNAPSHOT while paused)" if snapshot else ""),
                "Parameters : " + ", ".join(f"{k}={v}" for k, v in model.params.items()),
                f"R^2 (train): {fmt(tr['r2'], '.6f')}   Max Percentage Error (train): {fmt(tr['max_pct'], '.4f')}%"]
        if ts:
            head.append(f"R^2 (test): {fmt(ts['r2'], '.6f')}   Max Percentage Error (test): {fmt(ts['max_pct'], '.4f')}%")
        head += [f"Valid input range (training data): {rng}",
                 f"Regression was Run on : {self.start_time:%Y-%m-%d %H:%M:%S}",
                 f"Regression Duration: {end - self.start_time}"]
        self.vba_function = export_vba(model, head)
        self.code_text.delete(1.0, tk.END)
        self.code_text.insert(tk.END, self.vba_function)

    def pause_regression_func(self):
        if not self.running or not self.control:
            return
        self.control.pause = not self.control.pause
        if self.control.pause:
            self.pause_button.config(text="Resume Regression")
            self.log("⏸️ Regression paused ...")
            snap = self.trainer.snapshot()
            if snap is not None:
                self.generate_vba(snap, snapshot=True)
                self.log("   VBA snapshot of the current model is in the code window.")
            else:
                self.log("   (No snapshot available for this method at this stage.)")
        else:
            self.pause_button.config(text="Pause Regression")
            self.log("▶️ Resuming regression ...")
            self.code_text.delete(1.0, tk.END)

    def stop_iterations_func(self):
        if self.control:
            self.control.stop = True
            self.control.pause = False
            self.log("🛑 Stop requested - finishing with the current model ...")

    # =====================================================================
    # graphs
    # =====================================================================
    def _graph(self, key, title):
        w = self.graph_windows.get(key)
        if w and w[0].winfo_exists():
            return w
        top = tk.Toplevel(self.root)
        top.title(title)
        top.geometry("900x620")
        fig = Figure(figsize=(9, 6), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.graph_windows[key] = (top, fig, ax, canvas)
        return self.graph_windows[key]

    def view_iterations_graph(self):
        self._graph("iter", "Iterations vs Max Percentage Error")
        self.refresh_graphs()

    def view_prediction_fit(self):
        if self.model is None and (self.trainer is None or self.trainer.snapshot() is None):
            messagebox.showerror("Error", "Run a regression first.")
            return
        self._graph("fit", "Prediction Fit")
        self.refresh_graphs()

    def view_map(self):
        if self.data is None or self.split is None:
            messagebox.showerror("Error", "Run a regression first.")
            return
        self._graph("map", "Map View: actual vs predicted along speed lines")
        self.refresh_graphs()

    def refresh_graphs(self):
        for key, (top, fig, ax, canvas) in list(self.graph_windows.items()):
            if not top.winfo_exists():
                self.graph_windows.pop(key)
                continue
            ax.clear()
            getattr(self, f"_draw_{key}")(ax)
            fig.tight_layout()
            canvas.draw_idle()

    def _draw_iter(self, ax):
        if not self.iteration_errors:
            ax.set_title("No iterations yet")
            return
        arr = np.array([(a, b, c, np.nan if d is None else d) for a, b, c, d in self.iteration_errors], float)
        it, tr, ts, obj = arr.T
        if np.isfinite(tr).any():
            m = np.isfinite(tr)
            ax.plot(it[m], tr[m], "-", color=BLUE, lw=2, label="Max % error (train)")
            if np.isfinite(ts).any():
                ax.plot(it[np.isfinite(ts)], ts[np.isfinite(ts)], "-", color=ORANGE, lw=2,
                        label="Max % error (test)")
            ax.set_ylabel("Max percentage error (%)")
            ax.set_yscale("log")
            last = tr[m][-1]
            ax.text(0.98, 0.95, f"Latest train max error: {last:.3f}%", transform=ax.transAxes,
                    ha="right", va="top", bbox=dict(facecolor="white", alpha=0.7))
        if np.isfinite(obj).any() and not np.isfinite(tr).all():
            ax2 = ax.twinx() if np.isfinite(tr).any() else ax
            m = np.isfinite(obj)
            ax2.plot(it[m], obj[m], "-", color=MUTED, lw=1.5, label="Objective")
            ax2.set_ylabel("Optimizer objective")
        for x, lab in getattr(self, "iter_marks", [])[1:]:
            ax.axvline(x, color=MUTED, ls="--", lw=1)
            ax.text(x, 1.0, " " + lab + " starts", transform=ax.get_xaxis_transform(), fontsize=8,
                    color="#52514e", va="top")
        ax.set_xlabel("Iteration")
        ax.set_title("Iterations vs Max Percentage Error")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    def _current_model(self):
        return self.model or (self.trainer.snapshot() if self.trainer else None)

    def _draw_fit(self, ax):
        m = self._current_model()
        if m is None or self.split is None:
            return
        X, y, Xt, yt = self.split[:4]
        p = m.predict(X)
        ax.scatter(y, p, s=14, color=BLUE, label=f"Train ({len(y)})")
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        if len(yt):
            pt = m.predict(Xt)
            ax.scatter(yt, pt, s=22, color=ORANGE, marker="D", label=f"Test ({len(yt)})")
            lo, hi = min(lo, yt.min(), pt.min()), max(hi, yt.max(), pt.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#d03b3b", lw=1.5, label="Ideal (y = x)")
        ax.set_xlabel(f"{self.split[5]} actual")
        ax.set_ylabel(f"{self.split[5]} predicted")
        ax.set_title("Prediction Fit")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _draw_map(self, ax):
        m = self._current_model()
        if m is None:
            return
        X, y, Xt, yt, ins, out = self.split[:6]
        allX = np.vstack([X, Xt]) if len(Xt) else X
        ally = np.concatenate([y, yt]) if len(yt) else y
        test = np.r_[np.zeros(len(y), bool), np.ones(len(yt), bool)]
        sp = allX[:, 0]
        xcol = 1 if allX.shape[1] > 1 else 0
        speeds = np.unique(np.round(sp, 6))
        cmap = matplotlib.colormaps["Blues"]
        if len(speeds) > 12:                       # field data: colour by speed, no lines
            sc = ax.scatter(ally, allX[:, xcol], c=sp, cmap="Blues", s=12, label="Actual")
            ax.scatter(m.predict(allX), allX[:, xcol], c=sp, cmap="Oranges", s=12, marker="x", label="Predicted")
        else:
            for i, s in enumerate(speeds):
                k = np.isclose(sp, s)
                o = np.argsort(allX[k, xcol])
                col = cmap(0.35 + 0.6 * i / max(1, len(speeds) - 1))
                ax.plot(ally[k][o], allX[k, xcol][o], "o", color=col, ms=5)
                ax.plot(m.predict(allX[k])[o], allX[k, xcol][o], "-", color=col, lw=1.8)
                ax.annotate(f"{s:,.0f}", (ally[k][o][-1], allX[k, xcol][o][-1]), fontsize=8,
                            xytext=(4, 0), textcoords="offset points")
            if test.any():
                ax.plot(ally[test], allX[test, xcol], "D", mfc="none", mec=ORANGE, ms=8,
                        label="Held-out test points")
            ax.plot([], [], "o", color=MUTED, label="Actual")
            ax.plot([], [], "-", color=MUTED, label="Model")
        ax.set_xlabel(out)
        ax.set_ylabel(ins[xcol])
        ax.set_title(f"Map View: {out} along speed lines ({ins[0]} labelled)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # =====================================================================
    # code: save / feed / verify / SA&MA
    # =====================================================================
    def save_code(self):
        if not self.vba_function:
            messagebox.showerror("Error", "No VBA code to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".bas",
                                            filetypes=[("VBA module", "*.bas"), ("Text files", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                if path.lower().endswith(".bas"):
                    f.write(f'Attribute VB_Name = "{vba_name(self.split[5])}_Model"\n')
                f.write(self.vba_function)
            messagebox.showinfo("Save Code", "VBA code has been saved successfully.")

    def _target_workbook(self):
        if self.source_combobox.get() == "Excel file" and self.file_path:
            return self.file_path
        path = filedialog.askopenfilename(title="Workbook to feed the VBA into",
                                          filetypes=[("Excel macro workbook", "*.xlsm"), ("Excel", "*.xlsx")])
        return path or None

    def feed_code(self):
        if not self.vba_function:
            messagebox.showerror("Error", "No VBA code to feed.")
            return
        path = self._target_workbook()
        if not path:
            return
        try:
            import win32com.client as win32
            excel = win32.Dispatch("Excel.Application")
            wb = excel.Workbooks.Open(path)
            module = wb.VBProject.VBComponents.Add(1)
            module.CodeModule.AddFromString(self.vba_function)
            wb.Save()
            wb.Close()
            excel.Quit()
            messagebox.showinfo("Feed Code", "VBA code has been fed into the Excel file successfully.\n"
                                             "(Save as .xlsm to keep macros.)")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to feed VBA code into the Excel file: {e}\n\n"
                                          "Excel > Trust Center > Macro Settings > 'Trust access to the "
                                          "VBA project object model' must be ticked.")

    def verify_in_excel(self):
        if not self.vba_function or self.model is None:
            messagebox.showerror("Error", "Run a regression first.")
            return
        self.status("Verifying in Excel ...")
        try:
            import win32com.client as win32
            X, y, Xt, yt = self.split[:4]
            allX = np.vstack([X, Xt]) if len(Xt) else X
            ally = np.concatenate([y, yt]) if len(yt) else y
            idx = np.unique(np.linspace(0, len(allX) - 1, min(25, len(allX))).astype(int))
            xl = win32.DispatchEx("Excel.Application")
            xl.Visible = False
            xl.DisplayAlerts = False
            wb = xl.Workbooks.Add()
            try:
                wb.VBProject.VBComponents.Add(1).CodeModule.AddFromString(self.vba_function)
                fn = vba_name(self.model.output_name, "Output")
                xv = np.array([xl.Run(fn, *[float(v) for v in allX[i]]) for i in idx])
            finally:
                wb.Close(False)
                xl.Quit()
        except Exception as e:
            self.status("Ready")
            messagebox.showerror("Verify in Excel", f"Could not run the VBA in Excel: {e}\n\n"
                                                    "Enable 'Trust access to the VBA project object model'.")
            return
        pv = self.model.predict(allX[idx])
        diff = np.max(np.abs(xv - pv) / np.maximum(np.abs(pv), 1e-300))
        err = np.abs(xv - ally[idx]) / np.abs(ally[idx]) * 100
        self.log(f"Excel verification on {len(idx)} rows: max |Excel - Python| relative = {diff:.2e}; "
                 f"Excel vs actual: mean {err.mean():.3f}%, max {err.max():.3f}%")
        self.status("Ready")
        win = tk.Toplevel(self.root)
        win.title("Verification Results (Excel VBA)")
        tk.Label(win, text=f"Excel function vs Python model: max relative difference {diff:.2e}  "
                           f"({'PASS' if diff < 1e-9 else 'CHECK'})", font=("Segoe UI", 10, "bold"),
                 fg="#0ca30c" if diff < 1e-9 else "#d03b3b").pack(pady=6)
        cols = ("Row", "Actual", "Excel VBA", "Python", "Error vs actual %")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=20)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=130, anchor="e")
        for i, a, b, c in zip(idx, ally[idx], xv, pv):
            tree.insert("", "end", values=(int(i), f"{a:.6g}", f"{b:.8g}", f"{c:.8g}",
                                           f"{abs(b - a) / abs(a) * 100:.4f}"))
        tree.pack(fill=tk.BOTH, expand=True)

    def surge_adjust(self):
        """Same SurgeAdjustment + ManualAdjust macros as Regression_Tool.py (read from its source)."""
        path = self._target_workbook()
        if not path:
            return
        try:
            src = open(os.path.join(HERE, "Regression_Tool.py"), encoding="utf-8").read()
            fn = next(n for n in ast.walk(ast.parse(src))
                      if isinstance(n, ast.FunctionDef) and n.name == "surge_adjust")
            macros = [c.args[0].value for c in ast.walk(fn)
                      if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "AddFromString"]
            names = ["SurgeAdjustmentModule", "ManualAdjustmentModule"]
            import win32com.client as win32
            excel = win32.Dispatch("Excel.Application")
            wb = excel.Workbooks.Open(path)
            for code, name in zip(macros, names):
                m = wb.VBProject.VBComponents.Add(1)
                m.Name = name
                m.CodeModule.AddFromString(code)
            wb.Save(); wb.Close(); excel.Quit()
            messagebox.showinfo("Surge Adjust", "VBA macros have been added to the Excel file successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to add VBA macros to the Excel file: {e}")

    # =====================================================================
    # Greitzer
    # =====================================================================
    def greitzer_window(self):
        if self.data is None:
            messagebox.showerror("Error", "Load data first.")
            return
        cols = self.data.columns.tolist()
        win = tk.Toplevel(self.root)
        win.title("Moore-Greitzer Surge Extension")
        win.geometry("1250x820")
        frm = tk.Frame(win); frm.pack(fill=tk.X, padx=10, pady=8)
        boxes = {}
        guess = dict(Speed="Speed", Flow="ACFM", Head="Head_poly", Efficiency="Eff_poly")
        for i, (lab, default) in enumerate(guess.items()):
            tk.Label(frm, text=lab + ":").grid(row=0, column=2 * i, sticky="e")
            cb = ttk.Combobox(frm, state="readonly", values=[""] + cols, width=14)
            cb.set(default if default in cols else "")
            cb.grid(row=0, column=2 * i + 1, padx=4)
            boxes[lab] = cb
        tk.Label(frm, text="Zero-flow head / surge head:").grid(row=1, column=0, columnspan=2, sticky="e")
        kmode = ttk.Combobox(frm, state="readonly", values=["constant", "linear"], width=10)
        kmode.set("constant"); kmode.grid(row=1, column=2, sticky="w", padx=4)
        info = tk.Label(win, text="", anchor="w", justify="left", fg="#333333")
        info.pack(fill=tk.X, padx=10)
        nb = ttk.Notebook(win); nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        state = {}

        def run():
            from compressor_regression.greitzer import GreitzerMap, surge_region_points
            from compressor_regression.plots import compressor_map_plot, greitzer_plot
            s, q, h, e = (boxes[k].get() for k in ("Speed", "Flow", "Head", "Efficiency"))
            if not (s and q and h):
                messagebox.showerror("Error", "Pick Speed, Flow and Head columns.", parent=win)
                return
            g = pd.DataFrame({"speed": pd.to_numeric(self.data[s], errors="coerce"),
                              "acfm": pd.to_numeric(self.data[q], errors="coerce"),
                              "head": pd.to_numeric(self.data[h], errors="coerce")})
            if e:
                g["eff"] = pd.to_numeric(self.data[e], errors="coerce")
            builtin = self.source_combobox.get() != "Excel file"
            if builtin:
                x = self.data_extra
                for c in ("mass", "pr", "k_ideal", "zrt_m"):
                    if c in x:
                        g[c] = x[c].to_numpy()
            g["speed_units"] = "rpm"
            g["source"] = "user"
            g = g.dropna(subset=["speed", "acfm", "head"])
            if g.speed.nunique() > 15:
                messagebox.showwarning("Greitzer", "This data has no fixed speed lines (e.g. field data); "
                                       "the extension needs constant-speed lines.", parent=win)
                return
            try:
                gm = GreitzerMap(k_mode=kmode.get()).fit(g)
            except Exception as ex:
                messagebox.showerror("Greitzer", str(ex), parent=win)
                return
            sm = gm.summary()
            info.config(text=(f"{sm['n_lines']} speed lines · zero-flow/surge head = "
                              f"{sm['shutoff_over_surge_min']:.2f} · near-surge fit RMSE "
                              f"{sm['median_near_surge_rmse_pct']:.2f}% · head jump at surge "
                              f"{sm['max_head_jump_at_surge_pct']:.1e}% · branch crossing "
                              f"{sm['max_branch_dip_pct']:.2f}%"))
            for t in nb.tabs():
                nb.forget(t)
            tmp = tempfile.mkdtemp()
            name = self.sheet_combobox.get() or "map"
            figs = [("Head vs flow", os.path.join(tmp, "hq.png"), greitzer_plot)]
            if gm.thermo is not None and gm.f_eff is not None:
                figs.append(("Compressor map (PR vs mass flow)", os.path.join(tmp, "map.png"), compressor_map_plot))
            state["imgs"] = []
            for title, p, fn in figs:
                fn(gm, g, name, p)
                fr = tk.Frame(nb); nb.add(fr, text=title)
                img = tk.PhotoImage(file=p)
                f = max(1, int(np.ceil(img.width() / 1200)))
                img = img.subsample(f, f)
                state["imgs"].append(img)
                tk.Label(fr, image=img).pack()
            state["gm"] = gm
            state["pts"] = surge_region_points(gm) if (gm.thermo is not None and gm.f_eff is not None) else None
            self.log(f"Greitzer extension fitted on {name}: {sm['n_lines']} speed lines.")

        def export_csv():
            if "gm" not in state:
                return
            path = filedialog.asksaveasfilename(defaultextension=".csv", parent=win,
                                                filetypes=[("CSV", "*.csv")])
            if path:
                pts = state["pts"] if state["pts"] is not None else state["gm"].lines
                pts.to_csv(path, index=False)

        def export_vba_mg():
            if "gm" not in state:
                return
            self.vba_function = greitzer_vba(state["gm"], self.username)
            self.code_text.delete(1.0, tk.END)
            self.code_text.insert(tk.END, self.vba_function)
            self.log("Greitzer VBA (MG_SurgeACFM, MG_Head) is in the code window - Save/Feed Code to use it.")

        bar = tk.Frame(frm); bar.grid(row=1, column=3, columnspan=5, sticky="w", padx=10)
        ttk.Button(bar, text="Fit Greitzer Extension", command=run).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Export surge-region points (CSV)", command=export_csv).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Greitzer VBA to code window", command=export_vba_mg).pack(side=tk.LEFT, padx=4)
        run()

    # =====================================================================
    # clear / save / load / open
    # =====================================================================
    def clear_data(self):
        if self.running:
            messagebox.showinfo("Running", "Stop the regression first.")
            return
        for cb in self.input_boxes:
            cb.set("")
        self.output_combobox.set("")
        self.model = None
        self.vba_function = None
        self.iteration_errors = []
        self.split = None
        self.output_text.delete(1.0, tk.END)
        self.code_text.delete(1.0, tk.END)
        self.build_param_panel()
        messagebox.showinfo("Clear Data", "All data has been cleared, except the data source.")

    def save_regression(self):
        if self.model is None:
            messagebox.showerror("Error", "Nothing to save yet.")
            return
        data = dict(version=2, source=self.source_combobox.get(), file_path=self.file_path,
                    sheet_name=self.sheet_combobox.get(), preset=self.preset_combobox.get(),
                    input_columns=[cb.get() for cb in self.input_boxes], output_column=self.output_combobox.get(),
                    method=self.method_combobox.get(), params=self.model.params, mode=self.mode_selection.get(),
                    model=self.model, vba_function=self.vba_function, split=self.split,
                    output_text=self.output_text.get(1.0, tk.END), code_text=self.code_text.get(1.0, tk.END),
                    iteration_errors=self.iteration_errors, start_time=self.start_time)
        path = filedialog.asksaveasfilename(defaultextension=".mug", filetypes=[("MUG files", "*.mug")])
        if path:
            with open(path, "wb") as f:
                pickle.dump(data, f)
            messagebox.showinfo("Save Regression", "Regression data has been saved successfully.")

    def load_regression(self):
        path = filedialog.askopenfilename(filetypes=[("MUG files", "*.mug")])
        if not path:
            return
        with open(path, "rb") as f:
            d = pickle.load(f)
        if d.get("version") != 2:
            messagebox.showerror("Error", "This .mug file was saved by Regression_Tool.py; open it there.")
            return
        self.file_path = d["file_path"]
        self.file_entry.delete(0, tk.END)
        self.file_entry.insert(0, self.file_path or "")
        self.source_combobox.set(d["source"])
        try:
            self.on_source()
            self.sheet_combobox.set(d["sheet_name"])
            self.load_columns()
        except Exception:
            pass
        self.preset_combobox.set(d["preset"])
        for cb, v in zip(self.input_boxes, d["input_columns"]):
            cb.set(v)
        self.output_combobox.set(d["output_column"])
        self.method_combobox.set(d["method"])
        self.set_params(d["params"])
        self.mode_selection.set(d["mode"])
        self.model, self.vba_function, self.split = d["model"], d["vba_function"], d["split"]
        self.iteration_errors, self.start_time = d["iteration_errors"], d["start_time"]
        self.output_text.delete(1.0, tk.END); self.output_text.insert(tk.END, d["output_text"])
        self.code_text.delete(1.0, tk.END); self.code_text.insert(tk.END, d["code_text"])
        messagebox.showinfo("Load Regression", "Regression data has been loaded successfully.")

    def open_excel_file(self):
        if not self.file_path:
            messagebox.showerror("Error", "Please select an Excel file first.")
            return
        try:
            os.startfile(self.file_path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open the Excel file: {e}")

    def open_copilot(self):
        from copilot.ui_tk import open_copilot      # imported on click, so the Studio starts as before
        open_copilot(self.root)

    # =====================================================================
    def show_instructions(self):
        win = tk.Toplevel(self.root)
        win.title("How to Use - Regression Studio")
        win.geometry("700x720")
        head = tk.Frame(win, bg=PRIMARY, height=58); head.pack(fill=tk.X); head.pack_propagate(False)
        tk.Label(head, text="❔  How to Use", font=("Segoe UI", 16, "bold"), bg=PRIMARY, fg="white").pack(side=tk.LEFT, padx=18)
        text = tk.Text(win, wrap="word", font=("Segoe UI", 10), relief="flat", padx=14, pady=12)
        text.pack(fill=tk.BOTH, expand=True)
        text.tag_configure("h", font=("Segoe UI", 12, "bold"), foreground=PRIMARY, spacing1=10)
        steps = [
            ("1 · Choose the data", "Data Source = Excel file (Browse, then Select Sheet) or one of the built-in "
             "compressor datasets (Select Map). Built-in maps use polytropic head (ft·lbf/lbm), ACFM and polytropic efficiency."),
            ("2 · Preset and columns", "Flow preset: Speed, Head, HNN -> ACFM. Efficiency preset: Speed, ACFM, Head -> Eff. "
             "Custom: pick up to 6 inputs and 1 output yourself."),
            ("3 · Method and parameters", "Pick a method; its parameters appear as sliders, drop-downs and tick boxes. "
             "Reset parameters restores the defaults that scored best in the benchmark."),
            ("4 · Mode", "Simple = fit all data. Rigorous = hold out 15% random points. Hold out speed line = the selected "
             "speed line is never seen by the model, which tests prediction between speeds (the hard case)."),
            ("5 · Run", "Run Regression shows iterations live (polynomial and Gaussian-process optimizer steps, neural-net "
             "epochs, boosting trees). Pause shows a VBA snapshot of the model so far. Stop finishes with the current model."),
            ("6 · Graphs", "Error Percentage = iterations vs max % error (train/test). Prediction Fit = predicted vs actual. "
             "Map View = the model drawn along each speed line."),
            ("7 · VBA", "The code window holds a self-contained VBA function for any method. Save Code writes a .bas module; "
             "Feed Code inserts it into a workbook; Verify in Excel runs it inside Excel and compares it with Python."),
            ("8 · Greitzer Extension", "Fits the Moore-Greitzer cubic past surge on every speed line and draws the head-flow "
             "map and the PR-mass-flow compressor map with the predicted post-surge points; exports CSV and VBA."),
            ("Tip", "Degree-5 polynomials fit dense data well but swing between speed lines; check them with "
             "'Hold out speed line'. Gaussian process or spline are the safest defaults on real data."),
        ]
        for h, body in steps:
            text.insert("end", h + "\n", "h")
            text.insert("end", body + "\n")
        text.configure(state="disabled")
        ttk.Button(win, text="Got it!", command=win.destroy).pack(pady=8)


def greitzer_vba(gm, user="User"):
    """VBA for the post-surge branch: fan-law groups interpolated linearly in speed."""
    rows = []
    for N in sorted(gm.lines.speed):
        p = gm.params_at(N)
        rows.append((N, p["Q_surge"] / N, p["a_shutoff"] / N**2, p["b_semiheight"] / N**2, p["W_semiwidth"] / N))
    arr = lambda j: ", ".join(format(r[j], ".17g").replace("e", "E") for r in rows)
    n = len(rows) - 1
    return f"""' Moore-Greitzer post-surge branch (Regression Studio)  Run By : {user}  {datetime.datetime.now():%Y-%m-%d %H:%M}
' MG_Head(Speed, ACFM)   head on the Moore-Greitzer cubic (use for ACFM < MG_SurgeACFM(Speed))
' MG_SurgeACFM(Speed)    surge flow at that speed
' Fan-law groups (Qs/N, a/N^2, b/N^2, W/N) are interpolated linearly in speed between the
' fitted speed lines and held constant outside them.
Option Explicit

Private Function MG_Interp(ByVal Speed As Double, ByVal j As Integer) As Double
    Dim N As Variant, G As Variant, i As Long, t As Double
    N = Array({arr(0)})
    Select Case j
        Case 1: G = Array({arr(1)})
        Case 2: G = Array({arr(2)})
        Case 3: G = Array({arr(3)})
        Case Else: G = Array({arr(4)})
    End Select
    If Speed <= N(0) Then MG_Interp = G(0): Exit Function
    If Speed >= N({n}) Then MG_Interp = G({n}): Exit Function
    For i = 0 To {n} - 1
        If Speed <= N(i + 1) Then
            t = (Speed - N(i)) / (N(i + 1) - N(i))
            MG_Interp = G(i) + t * (G(i + 1) - G(i))
            Exit Function
        End If
    Next i
End Function

Public Function MG_SurgeACFM(ByVal Speed As Double) As Double
    MG_SurgeACFM = MG_Interp(Speed, 1) * Speed
End Function

Public Function MG_Head(ByVal Speed As Double, ByVal ACFM As Double) As Double
    Dim a As Double, b As Double, W As Double, t As Double
    a = MG_Interp(Speed, 2) * Speed ^ 2
    b = MG_Interp(Speed, 3) * Speed ^ 2
    W = MG_Interp(Speed, 4) * Speed
    t = ACFM / W - 1
    MG_Head = a + b * (1 + 1.5 * t - 0.5 * t ^ 3)
End Function
"""


if __name__ == "__main__":
    root = tk.Tk()
    app = StudioGUI(root)
    root.mainloop()
