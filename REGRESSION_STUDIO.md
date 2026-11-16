# Regression Studio (desktop app)

A desktop app for fitting one compressor map at a time. Pick a data source and a method, set the
method's parameters with sliders, and watch it train. Every model can be exported as an Excel VBA
function. The Greitzer Extension window extends each speed line past surge with the Moore-Greitzer
cubic, joined to the fitted curve with matching head and slope.

| File | What it does |
|---|---|
| `Regression_Studio.py` | The app (Tkinter) |
| `compressor_regression/studio_models.py` | The 8 methods, training with live iterations, VBA export |
| `compressor_regression/greitzer.py` | Moore-Greitzer surge extension |
| `compressor_regression/data.py` | Reads the team CSV files in `processed/` |
| `compressor_regression/plots.py` | Compressor-map and Greitzer plots |

The app adds no files to the pipeline and changes none of its outputs.

## Get the data

The app reads the team CSV files that `export.py` writes. Run the pipeline, or download them from
the data-v3 release:

```bash
mkdir -p processed
gh release download data-v3 -R kharvc1063/Systems_Final_Proj -p "*.csv" -D processed
```

## Run it

The app needs pandas, matplotlib and openpyxl, which are not in `uv.lock`. `--with` adds them for
this run only and leaves the locked environment unchanged:

```bash
uv run --locked --with pandas --with matplotlib --with openpyxl --with pywin32 python Regression_Studio.py
```

On macOS or Linux, leave out `--with pywin32`.

## Notes

- **Inputs and outputs.** The presets match the proposal: flow (ACFM) from Speed, Head and HNN,
  and polytropic efficiency from Speed, Flow and Head.
- **Excel features are Windows only.** Feed Code and Verify in Excel need Excel and pywin32. Save
  Code works everywhere.
- **SA & MA does not work in this repo.** That button reads its macros from `Regression_Tool.py`,
  which is not included here.
- **Greitzer needs at least 2 speed lines.** Rotor 37 has a single line, so the app shows a message
  for it. Field data has no fixed speed lines, so it cannot be extended either.
- **Results are not the benchmark.** The app is for exploring and exporting one map. Use `model.py`
  and the frozen folds for the method comparison.
