# Cointegration-Arbitrage

ML-2026 project, ESILV. Can the recent returns of other large US banks predict the next-day log-return of one bank (JPM)?

- Universe: JPM, BAC, C, WFC, GS, MS, USB, PNC, TFC, STT (daily adjusted close, 2015-2024, Yahoo Finance). BK was planned but returned no data; it was replaced by STT (see `data/raw/metadata.json`).
- Target: log-return of JPM on day t+1. Features: returns of the 10 banks and the equal-weight peer average (JPM excluded) on days t, t-1, t-2.
- Split by date: train 2015-2021, validation 2022, test 2023-2024 (held out).

## Reproduce

Python 3.12.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py          # writes data/raw/prices.csv and metadata.json
jupyter notebook notebooks/          # run 01 to 08 in order (03 and 04 write results/*.json used by 06)
```

Yahoo Finance data can be revised over time: on 2026-11-24 it already returned no history for BK. All results in the notebooks and the report use the snapshot committed in `data/raw/` (downloaded 2026-11-24 23:03 UTC, yfinance 1.8.0, SHA-256 of `prices.csv`: `c86526a32cb1af6d55f9aadd59616f3a806720fa68ab8a6047d2f2637123dc7b`). Do not re-run `src/download_data.py` to reproduce the results. Run it only to build a new dataset, and expect different numbers. The Moodle archive includes the same two files.

## Main result

No model beats a constant forecast equal to the training mean on the held-out period 2023-2024 (all MSE-gain intervals against the train mean contain 0). Models that beat the zero forecast do so through the positive drift of JPM in 2023-2024. See notebook 06.

## Dashboard

Interactive dashboard used for the defense: https://aaronwwwv.github.io/Cointegration-Arbitrage/

The page is `docs/index.html`. `docs/build_data.py` rebuilds `docs/data.json` from `src/` and `results/` with the frozen parameters (walk-forward forecasts on 2023-2024, the leakage demo on 2022, weekly prices).

## Layout

- `src/` download script, configuration, feature construction, metrics
- `notebooks/01_data_exploration.ipynb` data quality, stationarity, correlation, cointegration
- `notebooks/02_baseline.ipynb` baselines on the validation year 2022
- `notebooks/03_automl_walkforward.ipynb` AutoML v0.1, monthly walk-forward, classification version
- `notebooks/04_neural_ensemble.ipynb` neural network and ensemble (Krauss, Do and Huck, 2017), target relative to peers
- `notebooks/05_rolling_cointegration.ipynb` monthly rolling Engle-Granger pair selection
- `notebooks/06_final_test.ipynb` single evaluation on 2023-2024, trading rule with costs
- `notebooks/07_independent_checks.ipynb` recomputation of the `sector_lag*` columns and network grid extended beyond its edge (training period only)
- `notebooks/08_model_comparison.ipynb` every model on the same days with error, direction and risk metrics; writes the comparison tables in `report/tables/` and `results/`
- `results/` hyperparameters frozen before the test period
- `report/` LaTeX report (`Report_Group_10.tex`, compiled PDF) and figures
- `ai_governance/` contributions, prompt log, AI audit
