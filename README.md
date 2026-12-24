# Traffic decision audit — R05

**Research-review draft (25 December 2026), not submitted or published.** The published IEEE Access Residual Verification Cards paper remains a separate study: https://doi.org/10.1109/ACCESS.2026.3742656. R05 extends, rather than replaces, R04 and the frozen journal research.

[Interactive research application](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/) · [R04 frozen commit](https://github.com/shaikhamalkawi-ux/traffic-decision-audit/commit/0d38dc1959b6a32965c5e249e4835643256e7d89)

## Scientific contribution
A positive graph reference gives an exact signed defect propagation identity and a sharp local box bound. Numerical consistency and observational discrepancy are different. The signed reference interval supports the original predicted label only if all admissible observations agree. R05 proves that a label-preserving action-specific one-sided endpoint guard is maximal under the declared directional constraint. Empirical one-sided radii at q are no greater than the symmetric q radius, so the signed symmetric release set is nested in the action-specific set. Each one-sided calibration constraint covers at least q historically, but joint empirical coverage is only bounded by max(0,2q-1). Equal-tail calibration at (1+q)/2 per tail targets the same nominal joint fraction as the symmetric baseline. These are conditional arithmetic/historical calibration results, **not predictions, conformal coverage or future road-safety guarantees.**

## Actual R05 results
Four measured-speed benchmarks from three releases: Shenzhen, Los-loop (T-GCN); PeMSD7(M) (STGCN); and new PEMS-BAY (DCRNN), 325 stations, 180 complete days, 108/36/36 chronological split. PEMS-BAY's 52,116 rows are from January–June 2017; March 12 has 276 rows and is excluded by the complete-day rule. Fixed 3-hour origins, four forecast families, three horizons. Source graph is derived from coordinate proximity; not actual physical connectivity.

- Total 2,091,552 attempted, 2,068,520 eligible field queries; PEMS-BAY adds 1,123,200 eligible.
- Zero-defect graph reference makes 29,925 incorrect threshold decisions at threshold .70.
- At q=.90, threshold .70, action-specific adds 167,434 decisions without losing any signed symmetric releases; 1,647,817 releases satisfying the realized relevant one-sided condition are correct; 34,412 wrong decisions occur outside the condition. Across 37,233,360 dependent query/settings combinations, zero nesting and conditional-correctness failures; 2,000 endpoint checks; all 36 prior signed R04 groups reproduced.
- PEMS-BAY neural: signed symmetric 259,848 releases / 2,580 wrong (92.54% / 0.99%); action-specific 267,565 / 3,657 (95.29% / 1.37%); equal-tail joint 260,225 / 2,633 (92.67% / 1.01%). More release does not guarantee lower empirical risk. Wrong CLEAR and ALERT are separated.
- Historical quantiles are not predictive coverage; origins, zones and horizons are dependent. Additional geographic benchmark is not independent third-party replication.

## Reproduce
Use Python 3.12 with requirements.txt. Download the official upstream datasets; their existing terms apply. The public repository contains aggregate evidence and original research code, not raw third-party datasets or individual query records. Use source manifests to validate all bytes. For PEMS-BAY download the exact HDF5 file from the official DCRNN folder in r05_bay_source_manifest.json to R05_data/pems-bay.h5. Run:

1. python src/fetch_field_data.py
2. python src/run_field_experiment.py
3. python src/compare_exact_and_verify.py
4. python src/fetch_pems.py
5. python src/run_pems_external.py
6. python src/verify_directional.py
7. python src/verify_bay_source.py
8. python src/run_bay_r05.py
9. python src/audit_r05.py
10. python src/build_app_data.py
11. node tests/test_app.js

The R04 synthetic control can be rerun with python src/run_experiment.py; python src/audit_card.py. Static app works offline through docs/index.html. The app tests all 6,336 aggregate cells and 1,152 filter combinations, paper counts, boundaries and direction-specific accounting. It is not connected to live traffic systems. Code: CC0-1.0 for original materials only; upstream rights are unchanged.
