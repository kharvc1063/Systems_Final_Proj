# Data-driven compressor map modeling

06-763 final project. Compares fitting methods for compressor maps on NASA,
Petrobras and DATED data.

## Rebuild the environment

```bash
uv sync --locked
```

## Get the data

```bash
uv run python fetch.py
shasum -a 256 -c SHA256SUMS
```

`data/` is in `.gitignore`. The files are not committed. The NASA hand
transcriptions cannot be downloaded, so they are committed in `raw/`.

## Run it, in order

Stages are added here as they are built.

| Thing | Where |
|---|---|
| Shared paths and the zone rule | `common.py` |
| Downloaded inputs | `data/` |
| NASA hand transcriptions | `raw/` |
| Checksums of every input | `SHA256SUMS` |
| Models: held-out predictions for every fold (`uv run python model.py`) | `model.py` |
| Field Copilot: LLM assistant over the field-unit predictions (see its README) | `copilot/README.md` |

## AI disclosure
Used Claude AI to format and grammar check comments

I used Claude to draft `model.py`, and can explain any of it.