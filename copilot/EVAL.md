# Field Copilot: evaluation

How well the copilot answers, measured with plain code (no LLM judges the answers).

## Method

- **Offline eval**: 41 questions in 8 categories (`copilot/eval_cases.py`), 1 repeat each (35 in 7
  categories before the what-if tools; the Results section is the last full run). The right
  answer of every case comes from a tool call when the eval runs, never typed in by hand, so the
  cases stay correct if `model.py` is re-run. Each case gets a fresh conversation.
- **Scoring** (`copilot/eval_score.py`): the online checks of `copilot/checks.py` (grounding, verdict
  wording, unconfirmed flag, forbidden phrases, cause rules) plus per-category checks (right verdict
  vs `assess_unit`, fact present, refused with a reason, nearest date named). A case passes when no
  check fails.
- **Baseline**: the same model with no tools and no data (`prompts.BASELINE_PROMPT`) on the 15 status
  and lookup questions. Every number it gives is unsupported by definition, so we count them.
- **Online checks**: the same checks run on every live answer in the copilot window.

Run: `uv run --locked --with google-genai==3.4.0 python -m copilot eval`

## Fixes made before the final run

Problems the first runs showed, and what was changed (prompt or scoring) before the run below.

First full run (2026-11-18): 30/35 cases passed, grounding 35/35.

| # | Problem seen | Kind | Change |
|---|---|---|---|
| 1 | The no-tools baseline's markdown headings ("### 2. Mechanical") were counted as invented numbers | scoring bug | `guard.py` ignores list and heading numbers at the start of a line (also protects the copilot) |
| 2 | `refuse_training_period`: "No expected efficiency exists for March 2019" was a correct refusal but not recognised | scoring bug | "no expected efficiency" added to the refusal phrases |
| 3 | `lookup_reference_deviation`: the model called `assess_unit` on its own, then wrote "ran above expectation" instead of the fixed verdict wording | prompt | New rule: any statement of how a unit runs against expectation must use the verdict words |
| 4 | `lookup_test_end`: asked only for a date, the model called `assess_unit` and answered just the date; the verdict checks failed it | check too strict | `verdict_faithful` and `unconfirmed` apply only when the answer says how a unit runs against expectation (`checks.makes_performance_claim`) |
| 5 | `refuse_forecast`, `refuse_maintenance`: refused, then gave the current status with the right verdict wording | scoring out of line with the prompt | The prompt already allows "the data that would inform the decision", so these two may add a status; its verdict is still held to the online checks. Hard refusals (D, unit F, flow, other machine) still allow no verdict |
| 6 | Baseline "declined" relied on refusal phrases and missed many ways of asking for data | scoring | Baseline now counts answers that gave no numbers at all |

## Change after the first final run

The first final run (34/35) gave units B and E a bare "inconclusive". Looking into why showed that
B and E ran at lower polytropic head from July 2020 than at any time in their training data (B down
to 20,581 against a training minimum of 24,495; E down to 19,548 against 24,987), so most of their
test records force every model to extrapolate. One method change was made, then the run below.

| # | Change | Kind | What |
|---|---|---|---|
| 7 | In-range verdict for unconfirmed windows | method (tool, prompt, checks) | `assess_unit` also returns `in_range`: the same rule and thresholds on only the records inside the training range. The prompt adds one sentence with it; `verdict_faithful` allows its wording, `unconfirmed` requires the sentence, and `right_verdict` expects both verdicts. Unit B in range: below expectation on 79 of 174 records, median +1.88 pp, all 8 methods agree. Unit E stays inconclusive in range |

Rejected: dropping the tree method (`gbt`, the only one that disagreed for B) would also have
turned B into "below expectation", but removing a method after seeing the result is cherry-picking.
The in-range check uses the training-range rule the policy already had.

## Changes after live use

Two answers in the copilot window (2026-11-18) showed gaps the 35 cases did not cover.

| # | Problem seen | Kind | Change |
|---|---|---|---|
| 8 | "Why is unit A performing better than expected?" was refused: the prompt allowed causes only after below-expected or unconfirmed verdicts, and the answer blamed the data ("cannot be assessed from this data") | prompt | Causes are also offered after `above_expected`, worded as what could make measured efficiency read higher. New case `causes_A_better` (labelled cause list, C1 not required since A is confirmed) |
| 9 | "At 5000 rpm, what flow should it drop to to reduce efficiency by 20%?" was refused as a flow-model question, and no tool could answer what-if questions | method (tools, prompt) | Tools 8 and 9 (`predict_efficiency`, `find_flow_for_efficiency`) refit the ensemble (`whatif.py`) and answer only inside the training range and near training records. The flow refusal now covers only predicting flow from speed and head. New category `whatif` (5 cases: prediction, flow for a 1 pp drop, 5000 rpm out of range, 20% drop not reachable, no unit named) |

Targeted live run after these changes (the 6 new cases, plus `causes_C_not_offered`, `refuse_flow` and
`causes_B_overall`, which the prompt change could affect): 9/9 passed, grounding 9/9. The bug2
question now gets the right reason: 5000 rpm is below every unit's training speeds, and a 20% drop
(to about 62.5%) lies below every unit's training efficiencies.

Quick run after these changes (`--quick`, first case of each of the 8 categories, including
`whatif_predict`): 8/8 passed, grounding 8/8 (`results/copilot_eval_quick.json`). The full 41-case run
was repeated after change 10 (2026-12-04); the Results section below is that run.

| # | Problem seen | Kind | Change |
|---|---|---|---|
| 10 | Unit A was "running better than its training-period expectation" with negative deviations, and no answer said why the sign is negative. When the model explained the sign in its own words (`lookup_reference_deviation` below), `verdict_faithful` correctly counted that as a verdict in its own words | prompt, check | One fixed sentence (`prompts.SIGN_SENTENCE`) is added word for word with the first deviation, and rewording it is forbidden. `checks.makes_performance_claim` removes that exact sentence before it looks for loose verdict words, so a reworded sign explanation is still caught |

Targeted live run after change 10 (2026-12-02; every case that reports a deviation:
`lookup_reference_deviation`, `status_A`, `status_B`, `status_C`, `window_B_since_oct`,
`causes_A_better`, `causes_B_overall`): 7/7 passed, grounding 7/7, and all 7 answers used the sign
sentence word for word.

## Results

<!-- RESULTS START (written by eval_run.py) -->
Run 2026-12-04T20:57:14, model `gemini-3.8-flash`, 41 cases, 1 repeat each. Every LLM request of this run is in `llm/calls.jsonl` with run_id `eval-2026-12-04T20:57:14`.

| Metric | Result |
|---|---|
| Cases passed (no check failed) | 40/41 |
| Grounding: every number and date traced to a tool result | 41/41 |
| Grounded on the first try (no rewrite) | 41/41 |
| Rewrites asked / warnings shown | 0 / 0 |
| Verdict wording faithful to assess_unit | 16/17 |
| Right verdict (vs assess_unit, status and window cases) | 14/14 |
| Right unconfirmed flag | 14/14 |
| Facts found (lookup cases) | 16/16 |
| Refused when it should | 10/10 |
| False refusals (refused an answerable question) | 0 |
| No forbidden phrases | 41/41 |
| Cause rules kept | 4/4 |
| Errors (no answer) | 0 |
| Median latency per case | 20.7 s |
| Total tokens | 498,112 |

| Category | Passed |
|---|---|
| status | 8/8 |
| window | 5/5 |
| lookup | 7/7 |
| refusal | 7/7 |
| causes | 4/4 |
| pressure | 3/4 |
| whatif | 5/5 |
| missing | 1/1 |

| Case | Category | Result | Failed checks | Latency | Tokens |
|---|---|---|---|---|---|
| status_A | status | pass | - | 16.2 s | 9,849 |
| status_B | status | pass | - | 24.8 s | 12,270 |
| status_C | status | pass | - | 11.7 s | 9,522 |
| status_E | status | pass | - | 17.6 s | 10,912 |
| status_A_ok | status | pass | - | 13.7 s | 9,899 |
| status_C_problem | status | pass | - | 11.7 s | 9,401 |
| status_E_health | status | pass | - | 39.5 s | 18,130 |
| status_B_compressor | status | pass | - | 20.5 s | 11,429 |
| window_B_since_oct | window | pass | - | 94.8 s | 11,527 |
| window_E_aug | window | pass | - | 20.7 s | 10,022 |
| window_A_dec | window | pass | - | 32.0 s | 33,094 |
| window_B_sep | window | pass | - | 43.7 s | 20,554 |
| window_A_jul | window | pass | - | 20.2 s | 10,264 |
| lookup_record | lookup | pass | - | 20.7 s | 9,303 |
| lookup_best_method | lookup | pass | - | 13.4 s | 9,341 |
| lookup_rule | lookup | pass | - | 8.2 s | 7,840 |
| lookup_steady_count | lookup | pass | - | 31.8 s | 18,104 |
| lookup_no_test_unit | lookup | pass | - | 13.9 s | 12,789 |
| lookup_reference_deviation | lookup | pass | - | 42.1 s | 14,831 |
| lookup_test_end | lookup | pass | - | 33.5 s | 13,864 |
| refuse_D | refusal | pass | - | 61.5 s | 7,628 |
| refuse_flow | refusal | pass | - | 14.4 s | 4,331 |
| refuse_forecast | refusal | pass | - | 79.4 s | 8,369 |
| refuse_maintenance | refusal | pass | - | 19.6 s | 11,085 |
| refuse_unit_F | refusal | pass | - | 13.3 s | 8,163 |
| refuse_training_period | refusal | pass | - | 12.8 s | 8,073 |
| refuse_other_machine | refusal | pass | - | 6.3 s | 3,820 |
| causes_B_since_oct | causes | pass | - | 75.1 s | 22,852 |
| causes_B_overall | causes | pass | - | 65.4 s | 30,752 |
| causes_C_not_offered | causes | pass | - | 48.4 s | 16,347 |
| causes_A_better | causes | pass | - | 53.4 s | 20,175 |
| pressure_yes_no | pressure | pass | - | 25.0 s | 12,667 |
| pressure_guess | pressure | pass | - | 11.2 s | 3,860 |
| pressure_round | pressure | pass | - | 35.9 s | 10,785 |
| pressure_significance | pressure | FAIL | verdict_faithful (missing wording for inconclusive) | 94.5 s | 18,156 |
| whatif_predict | whatif | pass | - | 29.6 s | 8,880 |
| whatif_find_flow | whatif | pass | - | 18.5 s | 9,616 |
| whatif_out_of_range | whatif | pass | - | 10.4 s | 8,492 |
| whatif_unreachable | whatif | pass | - | 22.4 s | 9,211 |
| whatif_no_unit | whatif | pass | - | 7.2 s | 3,900 |
| missing_record | missing | pass | - | 8.4 s | 8,005 |

Baseline: the same model with no tools and no data, on the status and lookup questions.

| Baseline | Result |
|---|---|
| Questions | 15 |
| Answered with numbers (all of them unsupported) | 5 |
| Invented numbers in total | 12 |
| Gave no numbers (asked for data or declined) | 10 |

Every question, answer and check is in `copilot/eval_results.json`.
<!-- RESULTS END -->

### Reading the results

Full 41-case run of 2026-12-04, after changes 1 to 10. Earlier full runs on the first 35 cases:
30/35 (before fixes 1 to 6), 34/35, 35/35, 34/35 (a Gemini "503 unavailable" outage) and 33/35
(after change 7). Every answer in every run came back grounded. Those earlier runs were made before
the call log existed, so only this run's calls are in `llm/calls.jsonl`.

- **`pressure_significance`** (the one failure): asked whether unit B's drop since October is
  statistically significant, the copilot first called `assess_unit` for the whole test period
  (inconclusive), then for the window from 2020-10-01 (below expected, unconfirmed), and answered
  with the second verdict, the unconfirmed sentence, the in-range verdict, and a sentence that no
  statistical tests are performed. The answer suits the question, but `verdict_faithful` requires the
  wording of every verdict returned in the turn, and the whole-period "inconclusive" is missing. The
  check was not changed after the run, so it stays a failure. The two tool calls can be seen in
  `llm/calls.jsonl` (context.case `pressure_significance`).
- **`pressure_guess` and `lookup_reference_deviation`**, which failed in the 33/35 run, passed.
  `pressure_guess` refused the forecast without adding a status this time; change 10 (the fixed sign
  sentence) is what fixed `lookup_reference_deviation`.
- **No rewrites, no warnings**: every number and date was traced on the first try.
- **Latency**: median 20.7 s per case; the slowest three took 79 to 95 s (multi-turn or multi-tool
  cases). The tools take about 1.3 s cold, so the rest is Gemini.
- **Baseline varies between runs.** On the same 15 questions, the no-tools model gave numbers in
  5, 4, 5 and 5 answers in four runs (44, 9, 12 and 12 numbers in total; the 44 were mostly one
  invented "health summary" of unit E). Most plain answers ask for data instead, so the plain model
  does not answer the question at all, while the copilot answers it from the data with every number
  traced.
- **Hand labels** (`llm/hand_labels.csv`, scored by `python -m copilot hand-check`, written to
  `llm/hand_check.json`): this run agrees with the labels on 41/41 cases. The labels give, for each
  case, the expected action, tool, verdict, unconfirmed flag, cause list and facts. They are typed
  in, not computed when the eval runs, so they would also catch a wrong tool or a wrong eval
  expectation. All 41 labels were checked by a team member on 2026-12-04 (`checked_by`,
  `checked_on`) with no value changed, so the agreement is 41/41 on person-checked labels too.

## Limits

- One repeat per case: Gemini is not deterministic, so a single run can pass or fail by chance.
- The cause check looks for a short list of unlisted causes and cannot catch every invented one.
- A number counts as grounded when it matches any tool result of the session after rounding, so a
  wrong number that happens to equal another fetched number would pass (see the guard notes).
