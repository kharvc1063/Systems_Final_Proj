# Data-driven compressor map modeling

06-763 final project, Group 10: Mihir, Kharv, Pingfan and Dhruv.

The project compares fitting methods for compressor maps on NASA, Petrobras and DATED data.
It extends each map past the surge line with a Moore-Greitzer branch. A Field Copilot answers
questions about five Petrobras field units.

Every command below runs from the repository root. On Windows, run them in Git Bash.

## 1. Set up the environment

Install [uv](https://docs.astral.sh/uv/) once:

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then clone the repository and build the locked environment:

```bash
git clone https://github.com/kharvc1063/Systems_Final_Proj.git
cd Systems_Final_Proj
uv sync --locked
```

uv installs Python 3.12 (from `.python-version`) and the exact packages in `uv.lock`. The data
pipeline and the models need nothing else. Regression Studio, the Greitzer extension, the
copilot and the tests need packages that are not in `uv.lock`. Their commands below add them
with `--with` for that one run, and the locked environment stays unchanged.

## 2. Get the data

There are two ways. Option A reproduces the report's numbers exactly. Option B rebuilds
everything from the raw sources.

### Option A: download the frozen release (recommended)

Release `data-v3` holds the eleven files every result in the report was computed from. It needs
the [GitHub CLI](https://cli.github.com/) (`brew install gh` or `winget install GitHub.cli`).

```bash
gh auth login
mkdir -p processed
gh release download data-v3 -R kharvc1063/Systems_Final_Proj -p "*.parquet" -p "*.csv" -D processed
shasum -a 256 -c FROZEN_SHA256SUMS
```

Every line of the last command should end in `OK`. Never edit `FROZEN_SHA256SUMS`.

### Option B: rebuild from the raw sources

```bash
uv run --locked python fetch.py
shasum -a 256 -c SHA256SUMS
uv run --locked python pipeline.py
```

- `fetch.py` downloads every input from a pinned version into `data/`: the Petrobras ccp files,
  pyCycle's NCP01 map, DATED v1.0.0 from Zenodo and three NASA reports. It skips files that
  are already there, so it is safe to rerun after a failed download.
- `shasum -a 256 -c SHA256SUMS` checks every download. Every line should end in `OK`.
- The NASA PDFs are for reference only. The pipeline reads the committed hand transcriptions
  in `raw/`.
- `pipeline.py` runs the ten stages below in order. It writes `processed/` and `results/`.

A rebuild gives the same counts as the release. Values computed with CoolProp can differ in
the last digits between machines, so `shasum -a 256 -c FROZEN_SHA256SUMS` may report `FAILED`
for those files after a rebuild. Use Option A for the report's exact numbers.

| Stage | What it does | Writes |
|---|---|---|
| `load_vendor.py` | Petrobras vendor curves, rules V1 to V7 | `processed/records_vendor.parquet`, `results/load_vendor.json` |
| `load_dated.py` | DATED simulated maps, rules D1 to D8 | `processed/records_dated.parquet`, `processed/rejected_dated.parquet`, `results/load_dated.json` |
| `load_nasa.py` | NASA TP-1337 stages and Rotor 37, rules N1 to N6 and R1 to R3 | `processed/records_nasa.parquet`, `results/load_nasa.json` |
| `load_ncp01.py` | NASA NCP01 reference map, rules P1 to P7 | `processed/records_ncp01.parquet`, `results/load_ncp01.json` |
| `load_field.py` | Petrobras UTGCA field records, rules F1 to F7 | `processed/field.parquet`, `results/load_field.json` |
| `validate.py` (point rules) | Moves failing points to quarantine with a reason | `processed/clean.parquet`, `processed/quarantine.parquet`, `results/validate.json`, `results/gate_demo.txt` |
| `build.py` | Builds the three contract tables | `processed/maps.parquet`, `lines.parquet`, `points.parquet`, `results/build.json` |
| `validate.py` (tables) | Schema, key and reference checks; stops the run on a failure | nothing |
| `split.py` | Train/test folds and the benchmark subset | `processed/splits.parquet`, `points_benchmark.parquet`, `lines_benchmark.parquet`, `results/split.json` |
| `export.py` | CSV files for Regression Studio and the Greitzer code, rules X1 to X5 | `processed/*.csv`, `results/export.json` |

Each stage can also run alone, for example `uv run --locked python split.py`. Each reads only
what the stage before it wrote.

## 3. Regenerate the model results

```bash
uv run --locked python model.py
uv run --locked python field_scores.py
```

- `model.py` fits the fan-law baseline and the 8 learned methods on every fold of the
  benchmark, and on each field unit's training period. It writes
  `processed/predictions.parquet` (every held-out prediction) and `results/model.json`. It
  uses all cores and takes a while. Add `--workers 4` to limit the cores.
- To run a subset, name the sources and methods, for example:
  `uv run --locked python model.py --sources nasa_tp1337 petrobras_vendor --methods baseline poly gp`.
  Method names: `baseline`, `poly`, `fanlaw_poly`, `tps`, `gp`, `mlp`, `svr`, `gbt`, `spline_gp`.
- `field_scores.py` scores each method on each field unit's test period, from 1 July 2020. It
  writes `results/field_scores.json`.

## 4. Regenerate the Moore-Greitzer extension

```bash
uv run --locked --with pandas python -m compressor_regression.greitzer --all --no-plots
```

This fits the surge extension on all 139 maps in `processed/all_maps_long.csv`. It writes
`compressor_regression/results/greitzer/summary_all.csv`, with the head jump at the join, the
branch crossings and the near-surge error for each map.

For the showcase plots, leave out `--all --no-plots` and add `--with matplotlib`.

## 5. Run Regression Studio

```bash
uv run --locked --with pandas --with matplotlib --with openpyxl --with google-genai==3.4.0 python Regression_Studio.py
```

On Windows, also add `--with pywin32`. Feed Code and Verify in Excel need it, and they need
Excel. See [`REGRESSION_STUDIO.md`](REGRESSION_STUDIO.md) for what the app does.

## 6. Run the Field Copilot

The copilot calls Gemini on Vertex AI. It needs a one-time Google Cloud login and a `.env`
file: follow [`copilot/SETUP.md`](copilot/SETUP.md). It reads `processed/field.parquet` and
`processed/predictions.parquet`, so run step 2 and step 3 first.

```bash
uv run --locked --with google-genai==3.4.0 python -m copilot check-auth
uv run --locked --with google-genai==3.4.0 --with matplotlib python -m copilot ui
uv run --locked --with google-genai==3.4.0 python -m copilot ask "How is unit B doing?"
uv run --locked --with google-genai==3.4.0 python -m copilot eval
```

- `check-auth` should end with `Gemini login works.`
- `eval` reruns the 41-case evaluation. It rewrites the results tables in
  [`copilot/EVAL.md`](copilot/EVAL.md) and calls Gemini for every case.
- `uv run --locked python -m copilot unit_summary B` runs one tool by hand, with no LLM and
  no login.

See [`copilot/README.md`](copilot/README.md) for the design, the verdict rules and the results.

## 7. Run the tests

```bash
uv run --locked --with pytest --with matplotlib python -m pytest tests/
```

The tests need no network. The live Gemini test runs only with `COPILOT_LIVE=1` set.

## Where each result comes from

| Result | File |
|---|---|
| Data counts and cleaning rules (Option B only) | `results/load_*.json`, `results/validate.json`, `results/split.json`, `results/export.json` |
| Quarantined points and their reasons (Option B only) | `processed/quarantine.parquet` |
| Held-out predictions of every method | `processed/predictions.parquet`, `results/model.json` |
| Field-unit scores | `results/field_scores.json` |
| Moore-Greitzer fits | `compressor_regression/results/greitzer/summary_all.csv` |
| Copilot evaluation | `copilot/EVAL.md`, `copilot/eval_results.json` |

## Repository layout

| What | Where |
|---|---|
| Shared paths, schemas and the zone rule | `common.py` |
| Unit conversions and the gas model | `convert.py`, `peng_robinson.py` |
| Pipeline stages and their runner | `load_*.py`, `validate.py`, `build.py`, `split.py`, `export.py`, `pipeline.py` |
| Downloaded inputs (not committed) | `data/` |
| NASA hand transcriptions (committed) | `raw/` |
| Stage outputs (not committed) | `processed/`, `results/` |
| Checksums of the inputs and of release data-v3 | `SHA256SUMS`, `FROZEN_SHA256SUMS` |
| Models | `model.py`, `field_scores.py` |
| Regression Studio and the Greitzer extension | `Regression_Studio.py`, `compressor_regression/` |
| Field Copilot | `copilot/` |
| Tests | `tests/` |

## AI disclosure

Used Claude AI to format and grammar check comments.