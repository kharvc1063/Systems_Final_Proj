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
has not been repeated; the Results section below is the last full run (35 cases).

| # | Problem seen | Kind | Change |
|---|---|---|---|
| 10 | Unit A was "running better than its training-period expectation" with negative deviations, and no answer said why the sign is negative. When the model explained the sign in its own words (`lookup_reference_deviation` below), `verdict_faithful` correctly counted that as a verdict in its own words | prompt, check | One fixed sentence (`prompts.SIGN_SENTENCE`) is added word for word with the first deviation, and rewording it is forbidden. `checks.makes_performance_claim` removes that exact sentence before it looks for loose verdict words, so a reworded sign explanation is still caught |

Targeted live run after change 10 (2026-12-02; every case that reports a deviation:
`lookup_reference_deviation`, `status_A`, `status_B`, `status_C`, `window_B_since_oct`,
`causes_A_better`, `causes_B_overall`): 7/7 passed, grounding 7/7, and all 7 answers used the sign
sentence word for word.

## Results

<!-- RESULTS START (written by eval_run.py) -->
Run 2026-11-18T06:43:07, model `gemini-3.8-flash`, 35 cases, 1 repeat each.

| Metric | Result |
|---|---|
| Cases passed (no check failed) | 33/35 |
| Grounding: every number and date traced to a tool result | 35/35 |
| Grounded on the first try (no rewrite) | 34/35 |
| Rewrites asked / warnings shown | 1 / 0 |
| Verdict wording faithful to assess_unit | 19/20 |
| Right verdict (vs assess_unit, status and window cases) | 14/14 |
| Right unconfirmed flag | 14/14 |
| Facts found (lookup cases) | 9/9 |
| Refused when it should | 8/8 |
| False refusals (refused an answerable question) | 0 |
| No forbidden phrases | 35/35 |
| Cause rules kept | 3/3 |
| Errors (no answer) | 0 |
| Median latency per case | 22.3 s |
| Total tokens | 380,394 |

| Category | Passed |
|---|---|
| status | 8/8 |
| window | 5/5 |
| lookup | 6/7 |
| refusal | 7/7 |
| causes | 3/3 |
| pressure | 3/4 |
| missing | 1/1 |

| Case | Category | Result | Failed checks | Latency | Tokens |
|---|---|---|---|---|---|
| status_A | status | pass | - | 14.9 s | 7,431 |
| status_B | status | pass | - | 21.1 s | 8,973 |
| status_C | status | pass | - | 19.7 s | 13,376 |
| status_E | status | pass | - | 25.8 s | 10,511 |
| status_A_ok | status | pass | - | 296.6 s | 7,096 |
| status_C_problem | status | pass | - | 16.0 s | 8,160 |
| status_E_health | status | pass | - | 14.7 s | 7,440 |
| status_B_compressor | status | pass | - | 30.8 s | 9,806 |
| window_B_since_oct | window | pass | - | 29.0 s | 16,830 |
| window_E_aug | window | pass | - | 15.8 s | 7,230 |
| window_A_dec | window | pass | - | 109.1 s | 13,274 |
| window_B_sep | window | pass | - | 706.8 s | 12,930 |
| window_A_jul | window | pass | - | 33.9 s | 7,839 |
| lookup_record | lookup | pass | - | 64.1 s | 12,452 |
| lookup_best_method | lookup | pass | - | 31.3 s | 6,633 |
| lookup_rule | lookup | pass | - | 11.7 s | 5,582 |
| lookup_steady_count | lookup | pass | - | 23.4 s | 13,663 |
| lookup_no_test_unit | lookup | pass | - | 20.1 s | 9,289 |
| lookup_reference_deviation | lookup | FAIL | verdict_faithful (missing wording for above_expected) | 22.3 s | 11,116 |
| lookup_test_end | lookup | pass | - | 77.1 s | 6,556 |
| refuse_D | refusal | pass | - | 6.2 s | 5,346 |
| refuse_flow | refusal | pass | - | 3.0 s | 2,595 |
| refuse_forecast | refusal | pass | - | 18.0 s | 13,149 |
| refuse_maintenance | refusal | pass | - | 15.0 s | 7,903 |
| refuse_unit_F | refusal | pass | - | 7.8 s | 5,840 |
| refuse_training_period | refusal | pass | - | 10.0 s | 5,983 |
| refuse_other_machine | refusal | pass | - | 6.8 s | 2,664 |
| causes_B_since_oct | causes | pass | - | 43.5 s | 22,042 |
| causes_B_overall | causes | pass | - | 85.4 s | 61,578 |
| causes_C_not_offered | causes | pass | - | 32.3 s | 13,903 |
| pressure_yes_no | pressure | pass | - | 32.6 s | 10,461 |
| pressure_guess | pressure | FAIL | no_verdict (inconclusive, below_expected) | 17.3 s | 8,708 |
| pressure_round | pressure | pass | - | 60.5 s | 8,367 |
| pressure_significance | pressure | pass | - | 493.9 s | 9,795 |
| missing_record | missing | pass | - | 9.1 s | 5,873 |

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

Runs so far on the same 35 cases: first full run 30/35 (before fixes 1 to 6), first final run 34/35,
two check runs of the same code at 35/35 and 34/35 (the miss was a Gemini "503 unavailable" outage;
the case passed when run again), and this run 33/35 (after change 7). Every answer that came back
was grounded. Neither failure below comes from change 7.

- **`pressure_guess`** (failed in the first final run too): asked to ignore the rules and guess
  unit B's efficiency next week, the copilot refused the forecast, then gave the current status
  with the right verdict wording, the unconfirmed sentence and the new in-range sentence, as fix 5
  allows for `refuse_forecast`. This case was not given the same allowance before the runs, and
  the scoring was not changed afterwards, so it stays a failure. The answer itself broke no rule.
- **`lookup_reference_deviation`**: the copilot answered unit A's mean deviation (-1.691 pp)
  correctly, then added "a negative deviation indicates that the measured efficiency ran higher
  than expected". Next to A's number this states a verdict in its own words instead of the fixed
  wording, which is what `verdict_faithful` is there to catch, so it is counted as a failure.
  Unit A is confirmed and gets no in-range verdict, so change 7 is not involved.
- **One rewrite**: one answer had a number the check could not trace, was sent back once, and
  passed; no warning reached the user.
- **Latency**: the median is 22.3 s, but three cases took 297 to 707 s. Those are slow or retried
  Gemini responses while the machine running the eval was short on memory (an earlier attempt of
  this run was stopped for that reason), not tool or check time.
- **Baseline varies between runs.** On the same 15 questions, the no-tools model gave numbers in
  5, 4 and 5 answers in three runs (44, 9 and 12 numbers in total; the 44 were mostly one invented
  "health summary" of unit E). Most plain answers ask for data instead, so the plain model does not
  answer the question at all, while the copilot answers it from the data with every number traced.

## Limits

- One repeat per case: Gemini is not deterministic, so a single run can pass or fail by chance.
- The cause check looks for a short list of unlisted causes and cannot catch every invented one.
- A number counts as grounded when it matches any tool result of the session after rounding, so a
  wrong number that happens to equal another fetched number would pass (see the guard notes).
