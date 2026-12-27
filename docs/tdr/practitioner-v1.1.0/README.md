# TDR-Bench practitioner interface 1.1.0

[Open app — Ghassan Malkawi](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/tdr-bench.html). This interface uses the frozen **TDR-Bench evaluator 1.0.0** without modifying it.

## Start in three steps

1. Use the editable table (synthetic teaching example), select a built-in data example, or choose an Excel .xlsx or CSV file. The [Excel template](forecast_template.xlsx) and [CSV template](forecast_template.csv) contain the same synthetic teaching records.
2. Specify the threshold in the units of the observations, event direction, release budget, relative cost of a missed alert vs false alert, decision policy, and budget mode before looking at the test outcomes.
3. Run the decision audit. Compare MAE (prediction error), missed alerts, false alerts, issued coverage and weighted loss at the common operating point. Download CSV for Excel or JSON for programmatic reuse.

## Simple format (two models)

| Column | Meaning |
|---|---|
| partition | calibration or test; all calibration dates strictly before testing |
| date | YYYY-MM-DD or a genuine Excel date |
| item | unique item identifier per date and partition |
| observed | measured scalar outcome |
| reference | one causal reference value available when issuing the forecast |
| forecast_A | first model prediction |
| forecast_B | second model prediction |

One row represents one observed test/calibration item with two forecasts. The two model names and common horizon are set in the app. The adapter sets eligibility to true, one issue batch per date (B0), and duplicates the single reference into all three reference fields, as allowed by the core contract. It **does not infer missing forecasts, observations or references**. Use the full format when handling multiple issue batches, ineligible observations, more than two models or several reference sources/horizons. IDs and horizon labels should be stored as text, especially identifiers with leading zeros.

The template is a **synthetic illustration only**. Defaults: threshold 10, low alert, nominal daily budget 90%, cost ratio 5, Minimax. Six calibration and six test items, 5 test releases per model (floor(0.9 × 6) = 5). Model A MAE 0.3333, 1 missed alert and 2 false alerts, weighted loss 7; Model B MAE 1.2, 0 missed alerts and 0 false alerts, weighted loss 0. These deliberately constructed values illustrate an accuracy/decision-loss ranking reversal, not a field performance claim.

## Full format

Original schema: model,partition,date,batch,item,horizon,eligible,forecast,observed,ref_1,ref_2,ref_3. Use exact headers. See [frozen specification](../v1.0.0/README.md). All models must share keys, references and observations/eligibility; chronological calibration remains mandatory.

## File and compatibility limits

- XLSX: ordinary unencrypted .xlsx, named Data sheet preferred, otherwise first sheet. Row 1 (first nonempty row) must contain headers. Formula cells are rejected; paste values before uploading. Numeric Excel dates in date column are converted for both 1900 and 1904 calendar systems (Excel's fictitious 1900-02-29 is rejected). ISO date text is also accepted. External worksheet links, macros, .xls and .xlsm are unsupported.
- CSV: UTF-8, comma-separated. ISO dates. Both file types limited to 20 MB and 50,000 input rows; simple grid limited to 500 source rows. XLSX is parsed locally using native browser ZIP inflation and XML parsing. No data upload, external script CDN or account is required. Use a modern browser with DecompressionStream (deflate-raw); CSV is an alternative for older browsers.
- All inputs still pass the core validation. Result CSV contains unrounded metrics, settings, and retention denominators. Text beginning with spreadsheet formula operators is escaped for safety; numeric result cells remain numeric.
- Practical cases from actual historical traffic experiments are linked in the app. Raw historical third-party records are not distributed. The open UCI demonstration remains separate from the manuscript traffic validation.

License: original interface, template and test examples CC0 1.0. Cite the core software using [CITATION.cff](../v1.0.0/CITATION.cff). No live operational safety or clinical claims are made.

## Tests

Run `node --test test_io.mjs` after installing the dev-only XML parser `xml-js` (not needed by the browser). The test adapter converts an XML tree to the minimal DOM methods required by the importer. The browser uses native DOMParser.
