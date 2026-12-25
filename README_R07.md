# R07: When Residual Consistency Is Not Enough
Ghassan Malkawi, Higher Colleges of Technology. Conference author-review draft; not submitted or accepted. Existing R06 files are unchanged. [R07 application](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r07.html).

**Main contribution:** a conditional time-varying positive-operator defect identity and sharp signed box endpoints; additive minimax under disjoint geography quota bounds; real temporal holdout using NYC DOT speed measurements and a separate Chicago bus-GPS-derived source. R07 uses individual link low relative speed (threshold 0.70 multiplied by the training link q90), whereas R06 used zone averages. Do not directly interpret a numeric R06 vs R07 difference as improvement.

- NYC: 484,728 Jan–Apr upstream speed records; 552,345 May–Aug records across 16 links, all independent API total counts match. Training-only eligibility retains 12 links, including the recovered link. Frozen chronological calibration, then Apr and May–Aug evaluation. Chicago: 186,272 rows across 16 segments in 2 streets, 5 retain positive quality; dependent repeated decisions, not independent observations. Chicago is a separate fitted model, not zero-shot transfer.
- Matched 90% day quota, NYC late MLP 60 min: 54,600 eligible repeated records; 48,815 issued, directional→minimax false CLEAR 7,913→7,490, wrong 11,937→12,439, weighted illustrated loss/1,000 798.33→776.54. Counts reveal an omission–false-warning tradeoff, not uniform empirical advantage. The new tests use 5 seeds and two learned families. Calibration-only and causal completed-day rolling are separate.
- LION 24A and 24B: 7/16 location gates, 0/16 directed path gates; 0 verified inter-link edges, so do **not** interpret graph-vs-isolated ablation as physical topology test. Real proximity context: crash locations/dates only, not incident causality or actual adjudicated congestion. NYC ATR volume has no validated co-location (2 directional location records within 100 m); UK archived queries were reanalyzed using co-located observed volume.
- The 5:1 cost ratio is illustrative; 1, 2 and 10 sensitivity are in aggregates. False CLEAR means missing the declared low-speed label, not missing an adjudicated congestion incident. Neither minimax nor observed historical calibration certifies future field performance. R07 has no independent legal routing or prospective deployment validation.

## Reproduction
Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, pyarrow 25.0.1 (see environment manifest); GDAL OpenFileGDB via system Python for maps. Original numerical work uses only earlier partitions. Private evidence archives are retained by the author. Restore R06 official WebTRIS/NYC data and evidence, original R06 public manifests, R07 recovered link and collision archives under `R07/restored/{raw,public,evidence,missing,crashes,lion,lion24b}` using archive folder contents. The original R07 ATR file is under adjacent `R07_preflight/NYC_ATR_2024_JanApr.csv`; official query and all raw data sources are in provenance. The public repo contains code and permitted aggregates only, not third-party raw or individual observations.
Run code locally under `R07/code/` (copy the release source files there):
```sh
python code/prepare_nyc.py
python code/acquire_fresh.py
python code/check_fresh_counts.py
/usr/bin/python3 code/map_lion.py 24a
/usr/bin/python3 code/map_lion.py 24b
python code/events_volume.py
python code/run_r07.py nyc
python code/run_r07.py chicago
python code/audit_r07.py nyc
python code/audit_r07.py chicago
python code/recheck_events.py
python code/rolling_r07.py
python code/uk_volume.py
python code/verify_r07_math.py
python code/verify_r07_independent.py
```
Public aggregate tables can be reused without raw data; metrics are indexed by graph choice, source, horizon, model, nominal target, mode and cost ratio. Event/volume strata are retrospective, quotas fixed over whole day not applied inside each stratum. Zero releases yield undefined risk. All raw source terms remain applicable, CC0 only for author-owned code. No field safety certification.

## Sources
NYC DOT Traffic Speeds: https://data.cityofnewyork.us/d/i4gi-tjb9 ; NYPD collisions: https://data.cityofnewyork.us/d/h9gi-nx95 ; NYC LION archive: https://www.nyc.gov/content/planning/pages/resources/datasets/lion ; NYC ATR: https://data.cityofnewyork.us/d/7ym2-wayt ; Chicago: https://data.cityofchicago.org/d/4g9f-3jbs ; UK: https://webtris.highwaysengland.co.uk/api/swagger/ui/index . The R06 sources remain described in the repository root. Third-party raw observations and individual audit query evidence remain in the author's private Google Drive, not part of the public code license.
