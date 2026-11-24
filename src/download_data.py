"""Download daily adjusted close prices for the US large-bank universe.

Run from the repository root:
    python src/download_data.py

Output:
    data/raw/prices.csv      one column per ticker, adjusted close, indexed by date
    data/raw/metadata.json   tickers, period, download time and yfinance version
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["JPM", "BAC", "C", "WFC", "GS", "MS", "USB", "PNC", "TFC", "BK"]
# Used only if a ticker above returns no data after a retry. The swap is written to metadata.json.
FALLBACK = {"BK": "STT"}
START = "2015-01-01"
END = "2025-01-01"  # yfinance treats `end` as exclusive: last day kept is 2024-12-31

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def _download(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(
        tickers, start=START, end=END, auto_adjust=True, progress=False, threads=True
    )
    if raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    return close


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prices = _download(TICKERS)
    replaced = {}
    for t in [t for t in TICKERS if t not in prices or prices[t].isna().all()]:
        print(f"Retrying {t} alone")
        retry = _download([t])
        if t in retry and not retry[t].isna().all():
            prices[t] = retry[t]
            continue
        alt = FALLBACK.get(t)
        if alt is None:
            raise RuntimeError(f"No data for {t} and no fallback defined")
        print(f"{t} unavailable, replaced by {alt}")
        alt_prices = _download([alt])
        if alt not in alt_prices or alt_prices[alt].isna().all():
            raise RuntimeError(f"No data for {t} nor for its fallback {alt}")
        prices[alt] = alt_prices[alt]
        prices = prices.drop(columns=[t], errors="ignore")
        replaced[t] = alt

    final_tickers = [replaced.get(t, t) for t in TICKERS]
    prices = prices[final_tickers].sort_index()

    prices.to_csv(OUT_DIR / "prices.csv")
    meta = {
        "tickers": final_tickers,
        "replaced_tickers": replaced,
        "start": START,
        "end_exclusive": END,
        "rows": int(len(prices)),
        "first_date": str(prices.index.min().date()),
        "last_date": str(prices.index.max().date()),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "price_field": "Close with auto_adjust=True (split and dividend adjusted)",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("NaN per ticker:")
    print(prices.isna().sum().to_string())


if __name__ == "__main__":
    main()
