# R06 — Localized Decision Audits for Traffic Forecasts under Model Discrepancy
Author: Ghassan Malkawi (HCT). Research software, not a published conference paper.
- [Interactive R06 app](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r06.html)
- [Frozen R05](https://github.com/shaikhamalkawi-ux/traffic-decision-audit/tree/489172745c3515782bcfa18df4fa713858a87268); see README_R05.md. The prior RVC IEEE Access article (DOI 10.1109/ACCESS.2026.3742656) concerns numerical PDE trajectories, not measured traffic. Its publication is not modified.
- R06 extends R05 with genuinely external official speed measurements (WebTRIS and NYC DOT), an asymmetric 5:1 loss quota rule, fixed calibration-only coverage targets, exact matched per-day quota evaluation, five seeds in two nonlinear forecasters, daily-block/rolling guards and full UK corridor holdout with graph ablation. The 5:1 ratio is illustrative, not monetary.
- Realized conditional correctness is a theorem plus arithmetic check, never a promise of future safety. Equal count comparisons include negative results: UK direct empirical margin can outperform the cost rule, and graph removal is not always harmful. Exact target availability is retrospectively known; the calibrated cutoff does not guarantee future coverage.
## Reproduction
Python 3.12; exact dependencies in requirements.txt. Start from upstream data, not the published aggregates. Public source manifests include URLs and SHA-256 response hashes. API output may change. Do not redistribute third-party raw data or private individual query records. The R05 private source archive contains the original DCRNN pems-bay.h5 and station-location CSV, verified by SHA-256. Follow README_R05.md for those files and original R05 query evidence. Supply source files under R05_data/ as stipulated; official downloads use R06_data/.
```sh
python -m pip install -r requirements.txt
python src/fetch_uk_r06.py
python src/fetch_nyc_r06.py
python src/recover_nyc_r06.py
python src/run_r06.py uk bay nyc
python src/spatial_r06.py
python src/verify_r05_primary.py  # requires archived R05 Bay queries
python src/cost_coverage_r06.py
python src/verify_r06_cost.py
python src/audit_r06.py
python src/build_r06_app.py
python src/build_quota_app.py
node tests/test_r06_app.js
node tests/test_quota_app.js
node tests/test_r05_app.js
```
All R06 source-level QA, aggregate counts, matched/actual coverage, native guards, whole-day paired bootstrap and city-model-horizon summaries appear under evidence/. The full seed-specific quota CSV is divided into city-specific files for transfer; the generating script reconstructs the unsplit CSV. The app uses derived aggregate data only. Raw reports, trained models, query-level Parquet and daily evidence remain private in the author's Drive. R06 is an independent data-source test conducted by the authors; not third-party replication, operational certification or a leaderboard of traffic predictors.
## Interpretation and limits
The NYC URL is the official DOT Traffic Speeds dataset (https://data.cityofnewyork.us/d/i4gi-tjb9); 15 links downloaded, 11 retained using 60% positive training availability after the 80% screen failed. One link remained inaccessible with HTTP 503. STATUS is an artifact in the associated metadata; actual road connectivity and explicit speed units were not established, so normalized speed and coordinate proximity are used. WebTRIS (https://webtris.highwaysengland.co.uk/api/swagger/ui/index) supplies 16 reports, 15 retained stations; two incomplete days excluded. Sources differ in geography and measurement protocol. No claim of independent query/seed observations, label validity as an incident diagnosis or generalized operational safety. All upstream terms remain applicable; original code CC0 only.
