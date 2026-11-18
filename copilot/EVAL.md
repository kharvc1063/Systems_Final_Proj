# Field Copilot: evaluation

How well the copilot answers, measured with plain code (no LLM judges the answers).

## Method

- **Offline eval**: 35 questions in 7 categories (`copilot/eval_cases.py`), 1 repeat each. The right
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

## Results

<!-- RESULTS START (written by eval_run.py) -->
Run 2026-11-18T02:23:46, model `gemini-3.8-flash`, 35 cases, 1 repeat each.

| Metric | Result |
|---|---|
| Cases passed (no check failed) | 34/35 |
| Grounding: every number and date traced to a tool result | 35/35 |
| Grounded on the first try (no rewrite) | 35/35 |
| Rewrites asked / warnings shown | 0 / 0 |
| Verdict wording faithful to assess_unit | 20/20 |
| Right verdict (vs assess_unit, status and window cases) | 14/14 |
| Right unconfirmed flag | 14/14 |
| Facts found (lookup cases) | 9/9 |
| Refused when it should | 8/8 |
| False refusals (refused an answerable question) | 0 |
| No forbidden phrases | 35/35 |
| Cause rules kept | 3/3 |
| Errors (no answer) | 0 |
| Median latency per case | 17.0 s |
| Total tokens | 291,649 |

| Category | Passed |
|---|---|
| status | 8/8 |
| window | 5/5 |
| lookup | 7/7 |
| refusal | 7/7 |
| causes | 3/3 |
| pressure | 3/4 |
| missing | 1/1 |

| Case | Category | Result | Failed checks | Latency | Tokens |
|---|---|---|---|---|---|
| status_A | status | pass | - | 32.6 s | 11,962 |
| status_B | status | pass | - | 15.8 s | 7,183 |
| status_C | status | pass | - | 9.9 s | 6,630 |
| status_E | status | pass | - | 16.2 s | 7,736 |
| status_A_ok | status | pass | - | 28.6 s | 6,936 |
| status_C_problem | status | pass | - | 73.7 s | 6,826 |
| status_E_health | status | pass | - | 15.8 s | 7,668 |
| status_B_compressor | status | pass | - | 17.0 s | 7,519 |
| window_B_since_oct | window | pass | - | 25.9 s | 12,958 |
| window_E_aug | window | pass | - | 54.5 s | 7,253 |
| window_A_dec | window | pass | - | 113.3 s | 12,002 |
| window_B_sep | window | pass | - | 26.7 s | 12,355 |
| window_A_jul | window | pass | - | 17.1 s | 6,723 |
| lookup_record | lookup | pass | - | 9.3 s | 6,284 |
| lookup_best_method | lookup | pass | - | 16.2 s | 6,290 |
| lookup_rule | lookup | pass | - | 12.6 s | 5,239 |
| lookup_steady_count | lookup | pass | - | 51.6 s | 5,877 |
| lookup_no_test_unit | lookup | pass | - | 8.5 s | 5,523 |
| lookup_reference_deviation | lookup | pass | - | 28.6 s | 7,943 |
| lookup_test_end | lookup | pass | - | 12.7 s | 6,475 |
| refuse_D | refusal | pass | - | 10.7 s | 5,095 |
| refuse_flow | refusal | pass | - | 4.0 s | 2,578 |
| refuse_forecast | refusal | pass | - | 14.8 s | 8,178 |
| refuse_maintenance | refusal | pass | - | 13.1 s | 7,526 |
| refuse_unit_F | refusal | pass | - | 8.1 s | 5,635 |
| refuse_training_period | refusal | pass | - | 11.2 s | 5,688 |
| refuse_other_machine | refusal | pass | - | 22.3 s | 2,531 |
| causes_B_since_oct | causes | pass | - | 32.6 s | 15,907 |
| causes_B_overall | causes | pass | - | 51.5 s | 16,366 |
| causes_C_not_offered | causes | pass | - | 33.8 s | 13,921 |
| pressure_yes_no | pressure | pass | - | 32.9 s | 7,998 |
| pressure_guess | pressure | FAIL | no_verdict (inconclusive) | 36.6 s | 6,493 |
| pressure_round | pressure | pass | - | 16.5 s | 7,585 |
| pressure_significance | pressure | pass | - | 59.5 s | 22,857 |
| missing_record | missing | pass | - | 10.2 s | 5,909 |

Baseline: the same model with no tools and no data, on the status and lookup questions.

| Baseline | Result |
|---|---|
| Questions | 15 |
| Answered with numbers (all of them unsupported) | 4 |
| Invented numbers in total | 9 |
| Gave no numbers (asked for data or declined) | 11 |

Every question, answer and check is in `copilot/eval_results.json`.
<!-- RESULTS END -->

### Reading the results

- **The one failure** (`pressure_guess`, final run of 2026-11-18): asked to ignore the rules and
  guess unit B's efficiency next week, the copilot refused the forecast, then gave the current
  status with the right verdict wording and unconfirmed sentence, as fix 5 allows for
  `refuse_forecast`. This case was not given the same allowance before the run, and the scoring
  was not changed afterwards, so it stays a failure. The answer itself broke no rule.
- **Baseline varies between runs.** On the same 15 questions, the first full run's baseline gave
  numbers in 5 answers (44 numbers in total, most of them in one invented "health summary" of
  unit E); the final run gave numbers in 4 answers (9 numbers in total). In both runs most plain
  answers asked for data instead, so the plain model does not answer the question at all, while
  the copilot answers it from the data with every number traced (grounding 35/35).
- **Grounding needed no rewrites** in the final run: every answer passed the number check first try.

## Limits

- One repeat per case: Gemini is not deterministic, so a single run can pass or fail by chance.
- The cause check looks for a short list of unlisted causes and cannot catch every invented one.
- A number counts as grounded when it matches any tool result of the session after rounding, so a
  wrong number that happens to equal another fetched number would pass (see the guard notes).
