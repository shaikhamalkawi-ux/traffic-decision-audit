# TDR-Bench v1.0.0 — general threshold decision-risk benchmark

An independently runnable, dependency-free evaluator for competing numeric forecasts used in a common binary threshold decision. This frozen software version adapts R10's traffic evaluator to **any scalar domain**, both upper and lower alerts. No model training, proprietary data, package installation or account needed. Node.js 18+ or modern browser. It is an evaluation benchmark, not an operational safety certification or threshold recommendation.

## Reproduce

```sh
node cli.mjs examples/tank_low.csv 10 low .9 5 Minimax daily_eligible
node cli.mjs examples/air_indicator_high.csv 50 high .9 5 Minimax daily_eligible
node cli.mjs examples/uci_co_day_ahead.csv 2 high .9 5 Minimax issue_all
node --test tests/audit.test.mjs
```

Browser: https://shaikhamalkawi-ux.github.io/traffic-decision-audit/tdr-bench.html . User CSVs are processed locally in the browser; no upload to a server. JSON results are downloadable. The exact example outputs are in `expected/`. Historical R10 aggregates and R10 app are maintained separately; private traffic query records are **not** redistributed.

## Input contract

One UTF-8 CSV, one record per model and common query (partition, date, batch, item, horizon). Header:
`model,partition,date,batch,item,horizon,eligible,forecast,observed,ref_1,ref_2,ref_3`.
Partition is calibration or test, date ISO yyyy-mm-dd, other keys are nonempty strings, eligible true/false or 1/0 and missing observed allowed only if ineligible. Forecast and all three reference values finite. Repeat the same reference in all three columns if only one reference is available. All models must have identical keys, references, observations and eligibility (checked), both calibration and test must contain eligible observations for every horizon, all calibration dates precede all test dates. Each horizon is independently calibrated and scored. Use only forecasts and references available at issue time; the evaluator cannot verify provenance of supplied forecasts, references or eligibility. Specify the threshold, alert direction, costs and budget before examining test observations. High alert uses sign reflection with inclusive equality; all numbers in original units for MAE/RMSE. Reference intervals are directional empirical 90th percentiles (higher order statistic), not unconditional coverage guarantees.

For low alerts, the event is observed <= threshold. For high alerts the event is observed >= threshold. Five policies: Margin, Minimax (first reference), Union (all references), EmpiricalRisk (calibration empirical risks with Laplace smoothing and within-label margin quintiles; fallback when bin n < 30), ForecastInterval (calibration absolute-error radius). Sort increasing calibration-derived priority cost then descending slack then stable key. Retain floor(quota * candidates) separately for each group; daily_eligible is an retrospective eligible-only diagnostic, issue_all groups by date/batch and ranks all rows without future observations or eligibility. Neither policy guarantees zero errors. Misses and false alarms counted only on issued eligible queries. Evaluate MAE/RMSE over all eligible; loss per 1,000 eligible = 1000 * (ratio * missed + false alarms) / eligible. Report issued/candidates and scored issued/eligible together; low loss at very small issuance is not evidence of good performance, and abstention is unpriced. Ranking reversals count strictly opposite MAE and loss orderings (ties at 1e-12 omitted). Pair proportion is null if there are no non-tied pairs. Loss conditional on scored issuance is null if none. Do not compare settings without coverage and the same common support.

## Examples and provenance

* `tank_low.csv` and `air_indicator_high.csv`: original synthetic fixtures; deliberate sign flips and oracle-style constructed forecasts demonstrate software behavior only, **not real-world predictive performance**. The second is a sign/scale transform of the first, not independent evidence.
* `uci_co_day_ahead.csv`: open real-data demonstration using Saverio Vito (2008), *Air Quality*, UCI Machine Learning Repository, [DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F), CC BY 4.0. Source archive [download](https://archive.ics.uci.edu/static/public/360/air+quality.zip), SHA256 d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a. Rebuild via `python examples/prepare_uci.py 'air+quality.zip'`. CO(GT), 1–30 April 2004 calibration, 1–31 May 2004 test. Each day all 24 slots are issued at midnight, with forecasts and reference features exclusively from prior days; grouping label next_day_24_slots pools the daily forecast vector. Rows with no past same-hour history are not candidates; observed -200 is marked missing. Threshold 2 mg/m³ is an illustrative fixed test setting, not a health, regulatory or operational limit. No new manuscript claims or major experiments.
* Original R10 public analysis: https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r10.html

## Citation and license

Use the software citation in CITATION.cff and cite Vito separately when using the UCI demo. Original code and synthetic examples CC0; UCI adaptation CC BY 4.0 — see LICENSE.md. Do not include private data in public forks.

## Verification and preservation

The bundled tests ran 11/11 suites successfully, including an issue-time future-label mutation check and all five policies/two budget modes. Independent field parity: 7,020 comparisons to the original R10 evaluator at commit 9049534e2e5d6965e72c79e91e22b0165bde1513, maximum absolute numerical difference 3.11e-15. To rerun parity, supply the original R10 Python evaluator as an argument: `python tests/r10_parity.py /path/to/r10/code/tdr_bench.py` (requires R10 NumPy, pandas, pyarrow dependencies). Run the standalone app locally via `python -m http.server 8000` in the extracted software directory and visit http://localhost:8000/app.html. Verify `SHA256SUMS` before using. The standalone core and browser share the same JavaScript module.
