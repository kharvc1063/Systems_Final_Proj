# Field Copilot

An assistant for performance engineers that answers questions about the polytropic efficiency of
the Petrobras field compressor units A to E. It runs Gemini on Vertex AI with tool calling, inside
Regression Studio or on its own.

The one rule behind the design: **code computes, tools fetch, the LLM only asks, explains and
writes.** The LLM never produces a number of its own; every number it writes is checked against
the tool results before the user sees it.

## Run it

One-time setup (Google login, `.env`): see [`SETUP.md`](SETUP.md). Then:

| What | Command |
|---|---|
| The copilot window on its own | `uv run --locked --with google-genai==3.4.0 --with matplotlib python -m copilot ui` |
| Inside Regression Studio | see [`REGRESSION_STUDIO.md`](../REGRESSION_STUDIO.md), button **💬 Field Copilot** |
| Questions from the terminal | `uv run --locked --with google-genai==3.4.0 python -m copilot ask "How is unit B doing?" "Why?"` |
| One tool by hand, no LLM | `uv run --locked python -m copilot unit_summary B` |
| Check the Google login | `uv run --locked --with google-genai==3.4.0 python -m copilot check-auth` |
| Offline evaluation | `uv run --locked --with google-genai==3.4.0 python -m copilot eval` (see [`EVAL.md`](EVAL.md)) |
| Eval vs hand labels, no LLM | `uv run --locked python -m copilot hand-check` (see [`../llm/README.md`](../llm/README.md)) |
| Every LLM request (prompt, model version, date, raw response) | appended to `llm/calls.jsonl` automatically |
| Tests (no network) | `uv run --locked --with pytest --with matplotlib python -m pytest tests/` (without matplotlib the chart drawing test is skipped) |

`google-genai` and `matplotlib` are not in `uv.lock`; `--with` adds them for one run and leaves the locked environment
unchanged. Nothing outside `copilot/` was changed except a 5-line button hook in
`Regression_Studio.py`.

## How an answer is made

```
question ──> Gemini ──(tool calls)──> registry.py ──> tools.py ──> processed/predictions.parquet
                ^                                         │        processed/field.parquet
                └───────────── tool results (JSON) <──────┘
answer text ──> guard.py number check ──(fails)──> one rewrite request ──(still fails)──> warning
            ──> checks.py online checks ──> Answer checks panel + results/copilot_online_log.jsonl
```

The window: unit status sidebar (left, from `assess_unit` at startup, no LLM call), the selected
unit's efficiency chart above the answer cards (middle), and the Answer checks panel (right).
Every number on a card outside the answer text (chip, period, tiles) comes from the `assess_unit`
result through `ui_format.py`, which rounds for the screen only; the tools, the number check and
the prompt keep full precision.

| File | Job |
|---|---|
| `data.py` | Loads `predictions.parquet` and `field.parquet` once, reloads when the file changes |
| `tools.py` | The 9 tools. Plain Python, testable without the LLM |
| `whatif.py` | Refits the 8 ensemble methods on a unit's training records for what-if questions (same fits as `model.py`) |
| `registry.py` | Tool declarations for Gemini and one `call()` that never raises |
| `policy.py` | Turns deviations into a verdict (rules below) |
| `prompts.py` | The system prompt, fixed verdict wording, cause list C1 to C5, forbidden phrases |
| `guard.py` | The number check |
| `agent.py` | The loop: question, tool rounds (max 6), number check, rewrite once |
| `llm.py`, `config.py` | Vertex AI connection; settings from `.env` |
| `checks.py` | Online quality checks, shared by the window and the eval |
| `ui_tk.py` | The Tkinter window: header, unit sidebar, transcript, Answer checks panel, status and input |
| `ui_cards.py` | Question bubbles and answer cards (`card_model()` decides the content, tested without a window) |
| `ui_chart.py` | The efficiency chart of the selected unit (matplotlib, imported only when drawing) |
| `ui_format.py` | Display formatting: signed pp, whole percents, "6 Jul 2020" dates, plain variable names, status chips |
| `ui_theme.py` | Every colour, font and spacing value; text measuring without Tk font objects |
| `eval_cases.py`, `eval_score.py`, `eval_run.py` | The offline evaluation |

### Tools

| Tool | Returns |
|---|---|
| `list_units()` | Units A to E with record counts (all, steady, train, test, unsteady) and dates, and why a unit has no predictions |
| `unit_summary(unit)` | Test-period summary against the reference model |
| `get_deviations(unit, start, end, bucket)` | Deviations per method, whole window or per week/month |
| `get_record(unit, timestamp)` | One 12 h record, its expected values, and whether its inputs are inside the training range; nearest dates if there is no record |
| `compare_methods(unit)` | Test error of each fitting method; the best one |
| `assess_unit(unit, start, end, bucket)` | The verdict (below) with its evidence |
| `explain_rule(rule_id)` | What loader rule F1 to F7 means |
| `predict_efficiency(unit, speed_rpm, flow_acfm, head)` | What-if: each method's efficiency at an operating point that need not have been recorded, with the nearest training record |
| `find_flow_for_efficiency(unit, speed_rpm, target_eff_pct or change + change_unit, from_flow_acfm, head)` | What-if: the flow at a fixed speed where the median prediction reaches a target, with the flow range across methods |

**What-if tools**: `whatif.py` refits the 8 methods exactly as `model.run_field_unit` does; a test
checks the refits reproduce `predictions.parquet` on every test record (they match exactly). They
answer only where the models interpolate: every input inside the unit's training range **and** a
training record nearby (closer than 95% of training records are to their nearest neighbour, in
standardised inputs), so a point inside every range but where the unit never ran is refused. A head
left out is a weighted average of nearby training heads, and the answer says it was assumed. A
target that cannot be reached inside the training data is refused with the range that can be
reached. Unit D works here (it has training data, only no test data). Results describe the unit as
it ran before 1 July 2020.

### Terms

- **Reference model**: the linear fit (`model.py` `baseline`, polynomial degree 1) for every unit.
- **Expected efficiency**: what a model predicts from speed, flow and head, trained on each unit's
  steady records before 1 July 2020 and tested from 1 July 2020 (rules F6, F7).
- **Deviation**: expected minus measured, in percentage points (pp). Positive = running worse.
  Answers explain the sign once, in a fixed sentence (`prompts.SIGN_SENTENCE`).
- **Spread**: the range of the 8 ensemble methods' predictions; a wide spread means low confidence.

## Verdict rules (`policy.py`)

| Verdict | When |
|---|---|
| `too_few_records` | fewer than 10 test records in the window |
| `inconclusive` | the 8 methods' mean deviations do not all have the same sign |
| `within_band` | same sign, median under 1.0 pp |
| `below_expected` | all positive, median at least 1.0 pp: running below its training-period expectation |
| `above_expected` | all negative, median at most -1.0 pp: running better than expected |

**Unconfirmed**: more than half of the window's records have speed, flow or head outside the
unit's training range. The models extrapolate there, so the verdict keeps its direction but is
marked unconfirmed. A unit with no test records (D) is refused before any verdict.

**In-range verdict**: when a window is unconfirmed, `assess_unit` also returns `in_range`, the same
rule with the same thresholds on only the records whose inputs are all inside the training range.
There the models interpolate, so this part can be trusted. It describes the unit at its usual
operating conditions, not at the new ones, and the copilot says so.

Causes are offered only after a below, above or unconfirmed verdict (after "better than expected",
worded as what could make measured efficiency read higher), from a fixed list C1 to C5,
never ranked, always with "consistent with, but does not prove". C1 (operating point outside the
training range) is labelled a model limitation; C5 is a fixed sentence saying mechanical causes
(fouling, seal wear) cannot be assessed from this data.

### Assumptions

- `BAND_PP = 1.0` pp is a judgment call, not a published field-efficiency uncertainty.
- The training range is each input's own min and max, so a combination of inputs that never
  occurred together in training is not caught.
- The in-range verdict uses records selected by operating point, so it cannot say how the unit
  performs at the new (out-of-range) conditions.
- Only the efficiency model is used; the flow model was too weak to support claims. ("Which flow
  gives this efficiency" is answered by the efficiency model, through the what-if tools.)
- What-if support: the 95% nearest-neighbour distance (`policy.SUPPORT_QUANTILE`) is a judgment call.
  Head is only partly set by speed and flow (a fit on them explains about half to three quarters of
  its variance), so a what-if without a head carries that uncertainty.
- The copilot's numbers come from the frozen `model.py` predictions, not from the fits a user makes
  in Regression Studio (which use random or speedline splits with no timestamps).

## Results

What the copilot says today, from `assess_unit`:

| Unit | Whole test period | Inside the training range (when unconfirmed) |
|---|---|---|
| A | running better than its training-period expectation (median -1.97 pp, all 8 methods agree) | not needed: 35% of records outside |
| B | inconclusive, unconfirmed: 55% of records outside the range (head down to 20,581 against a training minimum of 24,495) | **below expectation on 79 of 174 records, median +1.88 pp, all 8 methods agree (+1.31 to +2.25)** |
| C | no clear change | not needed: 29% of records outside |
| D | refused: 104 steady records, all from 1 Jan to 7 Jul 2019; its 3 test-period records (22 to 24 Jul 2020) are unsteady (F6), so there is nothing to compare its model with | |
| E | inconclusive, unconfirmed: 56% of records outside (head down to 19,548 against 24,987) | still inconclusive (methods from -0.56 to +0.85 pp) |

B and E ran at lower head from July 2020 than at any time in the training data, even counting
unsteady records: a real change in operation, not an effect of the data split.

Evaluation results (41 cases, last full run on the first 35; grounding, refusals, baseline without tools): [`EVAL.md`](EVAL.md).

## Limits

- The number check matches after rounding, so a short number ("4 pp") can match a tool value by
  chance; the prompt asks for numbers with 2 decimals to make this rare (see `guard.py`).
- Dates written in words ("November 2020") are not checked, only YYYY-MM-DD dates.
- The cause check catches only a short list of invented causes.
- The copilot answers about efficiency of units A to E only; no forecasts, no maintenance advice.
