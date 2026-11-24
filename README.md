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
jupyter notebook notebooks/          # run 01 then 02
```

Yahoo Finance data can be revised over time. `metadata.json` records the download date and the yfinance version.

## Layout

- `src/` download script, configuration, feature construction, metrics
- `notebooks/01_data_exploration.ipynb` data quality, stationarity, correlation, cointegration
- `notebooks/02_baseline.ipynb` baselines on the validation year 2022
- `report/` report and figures
- `ai_governance/` contributions, prompt log, AI audit
