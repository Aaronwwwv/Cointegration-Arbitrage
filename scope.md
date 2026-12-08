# Business objectives and scope

## Question

Using only information available at the close of day t, can the recent returns of nine large US banks forecast the log-return of JPMorgan Chase (JPM) on day t+1 with a smaller squared error than a constant forecast?

Bank stocks share a sector and a market factor, so their returns move together on the same day. If part of this co-movement comes with a lag, a trader or a risk desk could use yesterday's moves of the other banks to anticipate JPM. Relative-value and pairs trading (Gatev, Goetzmann and Rouwenhorst, 2006) rest on the same idea.

## Users and use

- A trading desk that would take a daily long or short position in JPM, or in JPM against its peers.
- A risk desk that would adjust a one-day exposure to JPM.

A forecast is useful to them only if it beats what they would do without a model: predict zero, or predict the average past return.

## Data

- Daily adjusted closing prices from Yahoo Finance (`yfinance`), 2015-01-02 to 2024-12-31.
- Ten banks: JPM, BAC, C, WFC, GS, MS, USB, PNC, TFC, STT. BNY Mellon (BK) was planned and returned no data, so State Street (STT) replaced it.
- Download script: `src/download_data.py`. It records the download date and the library version in `data/raw/metadata.json`.

## Targets

- Main target: log-return of JPM on day t+1.
- Second target: log-return of JPM on day t+1 minus the average log-return of the nine peers on day t+1. It removes the sector move.

## Split

| Period | Dates | Use |
| --- | --- | --- |
| Train | 2015-2021 | fitting and cross-validation (`TimeSeriesSplit`) |
| Validation | 2022 | model comparison |
| Test | 2023-2024 | one final evaluation, with frozen models |

No random split. Every scaler and selection step is fitted on training data only.

## Success criterion

A model counts as useful if its gain in mean squared error over the reference forecast (zero, then the training mean) has a 95% block-bootstrap interval that excludes 0. If no model passes this test, that is still a valid answer, provided we report it with its uncertainty.

## Out of scope

- Intraday data, order books, news or fundamentals.
- Other target stocks.
- Execution: the trading simulation uses a fixed cost per trade and no market impact.

## Known risks

- Survivorship bias: the ten banks all exist today.
- Few market regimes: one validation year and a two-year test period.
- Multiple testing: many models are compared on the same days.
- Lookahead leakage through features built from returns. Each feature must use days up to t only.

## Organisation

Three modules, one owner each (see `ai_governance/CONTRIBUTIONS.md`): data and preprocessing (Aaron Dinguirard), baseline and AutoML (Maël Paget), advanced models and report (Ruben Salaun).
