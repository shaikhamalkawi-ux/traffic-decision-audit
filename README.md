# When Residual Consistency Is Not Enough
**Localized Decision Audits for Traffic Forecasts under Model Discrepancy** — research code and reproducibility companion (R03).

[Interactive research explorer](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/) · [Source benchmarks](https://github.com/lehaifeng/T-GCN)

The experiment distinguishes a numerical residual bound relative to a declared graph reference from a historically calibrated observational model-discrepancy budget. It compares six decision rules on held-out Shenzhen and Los-loop speed data across four forecasters and three horizons.

## Reproduce

Use Python 3.12 and the pinned requirements.

```sh
python -m venv .venv
# Activate .venv in your operating system.
python -m pip install -r requirements.txt
python src/fetch_field_data.py
python src/run_field_experiment.py
python src/compare_exact_and_verify.py
python src/run_experiment.py
python src/audit_card.py
python src/build_app_data.py
node tests/test_app.js
```

Open `docs/index.html` locally to use the static application. It uses only the exported aggregate metrics, not live traffic APIs. The tests verify aggregate cells, filter selections, primary manuscript counts, and abstention-rule boundaries. Scripts regenerate query-level outputs and model parameters locally. This public snapshot holds the executed aggregate evidence, configuration, verification outputs, and checksums, not the original third-party source CSVs, query-level field records, or numerical model parameter archives. The original data are obtained from the exact Git blobs identified in `source_data_manifest.json`.

## Evidence and limitations

- 339,072 attempted field queries, 316,040 eligible targets; overlapping zones and times are not independent trials.
- Observed error rates and coverage must be read together; they are not future reliability guarantees.
- At the primary setting, a zero-defect graph reference has 11,295 wrong observed labels across the cities. The local+budget rule for the neural forecast yields 4,525 releases / 57 wrong in Shenzhen and 18,760 / 39 in Los-loop.
- Actual sensor records contain source preprocessing limitations, including upstream Los-loop interpolation and Shenzhen zero coding. The app is for research exploration, not operational use.
- The nonlinear synthetic control is separate from measured-speed validation.

## Citation and upstream attribution

Use the repository's **Cite this repository** information for the software. The manuscript is a research draft; no conference acceptance or publication is claimed. The earlier, distinct RVC journal article is [Residual Verification Cards](https://doi.org/10.1109/ACCESS.2026.3742656), with its own [frozen repository snapshot](https://github.com/shaikhamalkawi-ux/residual-verification-cards/commit/17b40bbe268219f03e010cbed4583b4878dd204e).

T-GCN benchmark source: L. Zhao et al., “T-GCN: A Temporal Graph Convolutional Network for Traffic Prediction,” IEEE Transactions on Intelligent Transportation Systems, 21(9), 3848–3858, DOI: [10.1109/TITS.2019.2935152](https://doi.org/10.1109/TITS.2019.2935152).

## Licensing

CC0-1.0 applies to the original research software and original application code only. Third-party materials and source benchmarks retain their upstream terms; no blanket redistribution right is asserted. No raw third-party data are redistributed here.
