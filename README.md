# When Residual Consistency Is Not Enough
**Localized Decision Audits for Traffic Forecasts under Model Discrepancy** — research code and reproducibility companion (R04).

[Interactive research explorer](https://shaikhamalkawi-ux.github.io/traffic-decision-audit/) · [Source benchmarks](https://github.com/lehaifeng/T-GCN)

The experiment distinguishes a numerical residual bound relative to a declared graph reference from a historically calibrated observational model-discrepancy budget. It compares seven decision rules on held-out Shenzhen, Los-loop and PeMSD7(M) speed data across four forecasters and three horizons.

## Reproduce

Use Python 3.12 and the pinned requirements.

```sh
python -m venv .venv
# Activate .venv in your operating system.
python -m pip install -r requirements.txt
python src/fetch_field_data.py
python src/run_field_experiment.py
python src/compare_exact_and_verify.py
python src/fetch_pems.py
python src/run_pems_external.py
python src/verify_directional.py
python src/run_experiment.py
python src/audit_card.py
python src/build_app_data.py
node tests/test_app.js
```

Open `docs/index.html` locally to use the static application. It uses only the exported aggregate metrics, not live traffic APIs. The tests verify aggregate cells, filter selections, primary manuscript counts, and abstention-rule boundaries. Scripts regenerate query-level outputs and model parameters locally. This public snapshot holds the executed aggregate evidence, configuration, verification outputs, and checksums, not the original third-party source CSVs, query-level field records, or numerical model parameter archives. The original data are obtained from `source_data_manifest.json` and `pems_source_manifest.json`. PeMSD7 excludes cross-day transitions and resets at day boundaries; its 44 weekdays are split 24/10/10. Geographic overlap with Los-loop may exist; independent sensor identity is not established.

## Evidence and limitations

- 968,352 attempted field queries, 945,320 eligible targets; overlapping zones and times are not independent trials.
- Observed error rates and coverage must be read together; they are not future reliability guarantees.
- At the primary setting, a zero-defect graph reference has 21,569 wrong observed labels across three benchmarks. The local+budget rule for the neural forecast yields 4,525 releases / 57 wrong in Shenzhen and 18,760 / 39 in Los-loop.
- Actual sensor records contain source preprocessing limitations, including upstream Los-loop interpolation and Shenzhen zero coding. The app is for research exploration, not operational use.
- The signed guard preserves the original forecast label only when the entire reference-centered interval supports it. At the primary setting it adds 36,958 releases versus the symmetric exact-difference rule; 583,703 within-budget releases have zero wrong labels. Across 17,015,760 dependent query/threshold/quantile combinations the numerical release nesting and conditional implication have no violations. Empirical risk can increase: on PeMSD7 neural risk is 1.44% signed versus 0.84% local (coverage 80.16% vs 76.29%).
- The nonlinear synthetic control is separate from measured-speed validation.

## Citation and upstream attribution

Use the repository's **Cite this repository** information for the software. The manuscript is a research draft; no conference acceptance or publication is claimed. The earlier, distinct RVC journal article is [Residual Verification Cards](https://doi.org/10.1109/ACCESS.2026.3742656), with its own [frozen repository snapshot](https://github.com/shaikhamalkawi-ux/residual-verification-cards/commit/17b40bbe268219f03e010cbed4583b4878dd204e).

T-GCN benchmark source: L. Zhao et al., “T-GCN: A Temporal Graph Convolutional Network for Traffic Prediction,” IEEE Transactions on Intelligent Transportation Systems, 21(9), 3848–3858, DOI: [10.1109/TITS.2019.2935152](https://doi.org/10.1109/TITS.2019.2935152).

STGCN source: B. Yu, H. Yin, Z. Zhu, IJCAI 2018, [DOI 10.24963/ijcai.2018/505](https://doi.org/10.24963/ijcai.2018/505). [Pinned upstream source](https://github.com/VeritasYin/STGCN_IJCAI-18/tree/26308e61a5c61609577c31f39bd432f1768ceacc/dataset).

## Licensing

CC0-1.0 applies to the original research software and original application code only. Third-party materials and source benchmarks retain their upstream terms; no blanket redistribution right is asserted. No raw third-party data are redistributed here.
