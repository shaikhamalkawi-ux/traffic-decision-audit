# R08 | 131c residual | 26 December 2026
**When Residual Consistency Is Not Enough: Localized Traffic Decision Audits with Verified Road Paths and Matched Speed–Volume Evidence**

New release from R07, not a replacement of the published neural-PDE RVC study. Original project archive: the main Drive folder https://drive.google.com/drive/folders/1a0Gh1rB3dXWprTo-Z0A3eS0J2d30JMzP . Prior R07 folder https://drive.google.com/drive/folders/1L2XsGeIFb91seGrPJIDlG1ofw9yrnvYE ; exact R07 baseline ZIP https://drive.google.com/file/d/10BSmrQup6AeBV7veqI8CRREgOIexdBZY/view ; SHA-256 c96f0aa28b61a596b58f4d94dede3ad44f6e105f459fdda2a469da7759afe03e . R07 GitHub commit 76c8d426d0e7e62fff9ed151207125ba2e26477f remains in history.

## Results
38 M4/M5 stations, 34 induced historically verified road paths; 170 PeMS08 nodes (benchmark arcs only); 14 Aarhus reports (Bluetooth counts only). 10,183 NYC hours matched by facility/direction/hour, not sensor identity. 75 new trained models, 6,001,128 query rows (not independent observations), 3,001,644 eligible test rows. 1,044 aggregate and 78,948 daily rows, 12,000 interval theorem checks and 500 quota enumeration checks. Negative results: UK volume conditioning worsens decision loss; union coverage does not establish better decision loss; NYC whole LION topology and same-detector volume unavailable; Taiwan M05A HTTP 503. No claims of real-time guarantee, cross-city frozen transfer or independent peer review.

## Reproduction
Place the files in the indicated R08 directory. For NYC only, extract the verified baseline ZIP under baseline/R07_release such that baseline/R07_release/R07/early_nyc.parquet exists. Use Python 3.12 and requirements.txt. Raw new-source files and source manifests are private evidence archives. The original time-stamped acquisition log is authoritative; new downloads may differ. Verify SHA-256 before replay.

1. python code/map_webtris.py (historical OSM and WebTRIS site inventory)
2. python code/prepare.py uk pems08 aarhus (Aarhus acquisition metadata edges must be present in results)
3. python code/forecast.py uk pems08 aarhus (creates full query-level Parquet files)
4. python code/audit.py uk pems08 aarhus
5. python code/nyc_mta.py (requires R07 baseline)
6. python code/verify_r08.py
7. python code/make_figure.py
8. cd paper; tectonic main.tex; tectonic supplement.tex

The heavy query ledgers are retained as separately stored evidence if the main reproducibility ZIP excludes them; exact SHA-256 in manifest and deterministic recreation above. Aggregate/daily/strict/cutoff/bootstrap results are in the primary package. Toolchain versions and exact seeds logged. The chapter-level PDF is the paper, supplement is separate, LaTeX is editable. User can use Overleaf with XeLaTeX and Liberation Serif (or substitute locally available Times-compatible font after review).

## Public source and application
https://github.com/shaikhamalkawi-ux/traffic-decision-audit/tree/main/r08
https://shaikhamalkawi-ux.github.io/traffic-decision-audit/r08.html

Source data have their respective original licenses/terms. OSM data © OpenStreetMap contributors, ODbL. The public repository contains original code and only aggregates/provenance, not raw third-party records. The local source-licensed archive is for reproducibility. The empirical cost ratio is illustrative; not operational traffic guidance.

## Next-chat transfer
Continue from R08 in 131c residual. Preserve past versions. R08 already resolves directional connection/paired observed count on M4/M5 and independently validates on PeMS08 and Aarhus; do not rerun them absent a scientific reason. NYC facility-level match is not same detector; full NYC LION and ATR remain open. For a journal extension, prioritize prospective time-stamped operational release, independent physically verified corridors, physically co-located NYC count/speed, external loss elicitation, and frozen geographical transfer. For conference, use R08 and retain negative results.
