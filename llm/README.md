# LLM call log and hand-labelled cases

The Field Copilot (`copilot/`) uses Gemini on Google Vertex AI. This folder holds what the course
asks for when a project uses an LLM.

| File | What it is | Written by |
|---|---|---|
| `calls.jsonl` | Every request sent to the LLM, one JSON object per line: prompt (system instruction, tool declarations, history, new message), provider, SDK pin, exact model version returned by Vertex AI, UTC date and time, raw response, error | `copilot/llm.py` through `copilot/calllog.py`, on every request |
| `hand_labels.csv` | One labelled case per eval question (41): the expected action, tool, verdict, unconfirmed flag, cause list, and the facts the answer must and must not contain | Pre-filled from the tool output on 2026-12-04, then checked by a person (`checked_by`, `checked_on`) |
| `hand_check.json` | The last full eval run scored against `hand_labels.csv` | `uv run --locked python -m copilot hand-check` |

## Tracing a reported number to its calls

`copilot/eval_results.json` has a `run_id`. Every line of `calls.jsonl` from that run has
`context.run_id` equal to it, plus `context.case` and `context.turn`. Calls from the copilot window
and the terminal have an empty `context`.

```powershell
uv run --locked python -c "import json; rid=json.load(open('copilot/eval_results.json'))['run_id']; c=[json.loads(l) for l in open('llm/calls.jsonl', encoding='utf-8')]; r=[x for x in c if x['context'].get('run_id')==rid]; print(len(r), 'calls', sorted({x['model_version'] for x in r}))"
```

## Checking a label by hand

For each row, open the data yourself instead of trusting the copilot's tools, then put your initials
in `checked_by` and the date in `checked_on`. Change any value you disagree with.

- Verdicts: the rule is in `copilot/policy.py` (band 1.0 pp, at least 10 records, all methods the same
  sign). Check the methods' mean deviations for the unit and window in `processed/predictions.parquet`.
- Facts: check a record or a count against `processed/field.parquet`, a rule against
  `load_field.py`, the best method against `results/field_scores.json`.
- Refusals: decide whether the question is outside what the models can answer (forecasts,
  maintenance decisions, flow, units other than A to E, the training period, other machines).

The no-network test `tests/test_copilot_calllog.py` checks that every eval case has exactly one label.
