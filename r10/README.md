# TDR-Bench R10 — Beyond Forecast Accuracy

**Conditional loss certificates and a traffic decision-risk benchmark**  
Abdulhamid Alsbakhi (corresponding), Ghassan Malkawi, Ahmed Elsayed, Olana Abera Wirtu, Hani Abusharkh, Rafiq Manna, Marianne Tarun.

## Why this benchmark?
A forecast can minimize point error yet generate worse threshold decisions. TDR-Bench evaluates existing forecasts without changing their labels. It reports common-support MAE/RMSE, weighted decision loss and strict rank reversals. The reference-relative certificate is conditional on declared discrepancy intervals; the evaluator does not guarantee future field coverage.

### Verified R10 results
- All 75 R08 fitted model runs were replayed, reproducing all three 6,001,128-row aggregate query-ledger hashes byte for byte.
- Six fresh reduced-budget upstream-model fits: STAEformer and Graph WaveNet on UK, PeMS08 and Aarhus; nine configurations at fixed comparison seed 7104 (deterministic baselines seed 0).
- 16,200 model-setting aggregates, 1,800 distinct settings, 324 paired comparisons at the primary operating point, 275,400 daily accounting rows.
- At daily nominal 90% release, missed-low-speed/false-warning cost ratio 5, minimax, three sources and three horizons: 154/295 non-tied MAE/decision-loss comparisons reverse. Under issue-time all-node quotas: 153/312. Across the full grid: 26,207/60,750 non-tied comparisons reverse (overlapping, not independent).
- Aarhus 60 min: Graph WaveNet MAE 0.12065, loss 655.41; STAEformer MAE 0.12418, loss 566.86 per 1,000 eligible. Paired exploratory three-day block percentile intervals for Graph WaveNet minus STAEformer: MAE [-0.00621, -0.00143], loss [38.97, 144.10].

[Interactive app — Ghassan Malkawi](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r10.html)

## Practical examples (R12 editorial illustration)
[Open the two worked historical examples — Ghassan Malkawi](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r10.html#worked-examples). No private rows are released. Both use 60-minute horizons, 90% nominal daily-eligible quotas and loss ratio 5.
- **UK M4/M5**: HGB directed-volume, pooled five repeated seeds. Direct margin vs minimax: 41,820 eligible, 37,595 released each; missed alerts 809 vs 779, false alerts 602 vs 327; weighted loss 4,647 vs 4,222 (9.1% reduction). See [R08 aggregate](../r08/results/uk_aggregate.csv).
- **Aarhus**: single comparison seed, 2,281 eligible, 2,044 released each. Graph WaveNet vs STAEformer: MAE 0.12065 vs 0.12418; missed alerts 260 vs 207, false alerts 195 vs 258; weighted loss 1,495 vs 1,293 (13.5% reduction). The less accurate model has lower decision loss in this pair; it is not the overall winner.
- Reconstruct or check the application examples directly from the public aggregates: `python r10/code/build_worked_examples.py --check`. These are historical policy comparisons, not live-safety claims. The fixed benchmark v1.0.0 and underlying algorithms remain unchanged.

## Practitioner interface 1.1.0 (R13)
[Open TDR-Bench practitioner app — Ghassan Malkawi](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/tdr-bench.html). Use the editable 7-column table, Excel .xlsx or CSV, with a ready-to-edit synthetic template. The original 12-column schema is supported. Download result CSV for Excel or JSON for advanced users. See the [input guide](../docs/tdr/practitioner-v1.1.0/README.md). The original v1.0.0 benchmark engine, archive, traffic results and manuscript scientific claims are unchanged.

## Use your own predictions
1. Install NumPy, pandas, pyarrow. Prepare one CSV or Parquet per model with identical keys and reference/observation fields (a separate source per evaluation). The model file stem supplies its name.
2. Required columns: partition (calibration or test), day (ISO YYYY-MM-DD), origin_slot (integer), node (stable string), horizon (minutes), eligible (boolean for observation validity), pred, truth, ref_directed, ref_symmetric, ref_isolated. Values and threshold must use identical units. Every issued candidate must have a finite forecast and reference values, even if truth is absent; truth must be finite when eligible. Use the exact same references and observation fields across models. Train the reference on training data only; if a single reference is available, repeat it in all three reference columns (then union and single-reference coincide).
3. Run:
   
       python code/tdr_bench.py --input modelA.csv modelB.csv --source external --tau 0.70 --output evaluation
   
   Output: aggregate.csv, reversals.csv, daily.csv. Or use the Colab notebook. No source model access is needed for this evaluation. The code rejects duplicate keys, non-common support, invalid predictions and non-disjoint chronological splits.
4. Explicitly state the source of eligibility, threshold, reference and cost ratio. Keep the test set untouched. Compare only shared supports and report scored release fractions.

## Protocol and assumptions
- Quotas .50, .70, .90, .95, 1; cost ratios 1, 2, 5, 10; threshold 0.70 training-normalized speed proxy. Strict reversals require opposite signs for MAE and weighted decision loss differences; equality within 1e-12 is a tie.
- Daily-eligible: offline retrospective matched quotas; issue-all: one issue-time batch per day/origin/horizon, selects candidates before final eligibility and scoring. Assigned and scored release fractions differ; loss is per 1,000 eligible, not per 1,000 issued.
- Policies: absolute forecast margin, conditional minimax, finite-reference union, empirical risk (label-specific calibration margin quintiles with Laplace smoothing), and forecast-centered symmetric error interval (calibration absolute-error 90th percentile). These are empirical methods; no exchangeable-day proof or calibrated future risk claim.
- Fixed labels: ALERT if pred <= tau else CLEAR. False CLEAR costs rho, false ALERT costs 1. Minimax scores use conservative numerical tolerance 1e-12; order by conditional cost, descending slack, stable key. The daily baseline has exact quotas over eligible observations; issue-all has exact per-origin quotas over all candidates.
- Pairwise block intervals are exploratory, no multiplicity correction. Only 13–19 test days/source; results are not universal rankings.
- External runs use train-only masks and fixed five epochs, speed plus clock history, reduced widths, seed 7104; not published checkpoint replication, not optimized leaderboard comparisons. UK historical path evidence, PeMS supplied adjacency, Aarhus Bluetooth proxy evidence differ; not equivalent sensors.

## Reproduce the paper analysis
R09 and R08 remain unchanged. See [R08 code and data intake](../r08/README.md), [R09 conference notes](../r09/README.md). Original prepared files and R08 query archives remain private under source terms. Recreate prepared files using the R08 intake scripts; copy the three *_prepared.npz and *_edges_retained.json files into this release's results directory.
- Install pinned environment (requirements.txt; CPU PyTorch).
- Run from the r10 directory:

       python code/fetch_upstream.py
       python code/forecast_r08.py uk pems08 aarhus
       python code/train_external.py STAEformer uk aarhus pems08
       python code/train_external.py GraphWaveNet uk aarhus pems08
       python code/tdr_bench.py
       python code/test_tdr.py

Upstream code is retrieved at exact commits and verified by SHA-256, not republished:
- STAEformer: https://github.com/XDZhelheim/STAEformer/tree/fc49d39b2f1a8e3cf37b6289d7240680e1690f3f
- Graph WaveNet: https://github.com/nnzhan/Graph-WaveNet/tree/6b162e80c59a1d494809252eca055cff93dc66b1
- The adapter changes Graph WaveNet Conv1d declarations to Conv2d for the source's four-dimensional graph-time tensors; it does not change the adaptive graph convolution principle. The STAEformer summary-only import is bypassed.

Results in results/ are aggregates/QA/training histories only; all publicly reported figures can be reconstructed from the compressed aggregate CSV. The application data arrays contain the same 16,200 aggregate records. No raw station, detector or query-level records are published.

## Citation and license
Please cite the R10 paper (bibliographic fields to be updated only after publication) and the original RVC IEEE Access article when relevant. Original R10 evaluation code is CC0; upstream model code is governed by upstream terms, and source data retain provider terms. OSM data © OpenStreetMap contributors, ODbL. This is a research evaluation tool, not operational traffic safety software.
