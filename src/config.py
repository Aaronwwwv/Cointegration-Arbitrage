"""Shared settings: paths, universe, target and chronological split dates."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "report" / "figures"

SEED = 42
TARGET = "JPM"

# Chronological split, by decision date t (the target is the log-return of t+1).
TRAIN_END = "2021-12-31"   # train: 2015-01-07 .. 2021-12-31 (first days lost to lags)
VAL_END = "2022-12-31"     # validation: 2022
                           # test: 2023-01-01 .. 2024-12-30, kept untouched until the final model

N_LAGS = 3  # features use returns of days t, t-1 and t-2


def tickers() -> list[str]:
    """Tickers actually downloaded (BK may have been replaced, see metadata.json)."""
    return json.loads((RAW_DIR / "metadata.json").read_text())["tickers"]

RESULTS_DIR = ROOT / "results"   # small JSON files passed between notebooks (selected hyperparameters)
