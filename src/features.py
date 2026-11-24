"""Log-returns, feature matrix and chronological split.

Convention: one row per decision date t.
- features: information known at the close of day t (returns of t, t-1, ..., t-N_LAGS+1)
- target:   log-return of the target stock on day t+1
"""
import numpy as np
import pandas as pd

from src import config


def load_prices() -> pd.DataFrame:
    prices = pd.read_csv(config.RAW_DIR / "prices.csv", index_col="date", parse_dates=True)
    return prices[config.tickers()].sort_index()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """r_t = ln(P_t / P_{t-1}). The first row is dropped because it has no previous price."""
    return np.log(prices).diff().iloc[1:]


def build_dataset(returns: pd.DataFrame, target: str = config.TARGET,
                  n_lags: int = config.N_LAGS) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) aligned on decision date t.

    X columns:
      <TICKER>_lag<k>   log-return of TICKER on day t-k, for every ticker including the target
      sector_lag<k>     equal-weight mean return of the peers on day t-k, target excluded
    y: log-return of the target on day t+1
    """
    peers = [c for c in returns.columns if c != target]
    sector = returns[peers].mean(axis=1)  # leave-one-out: the target is not in the average

    cols = {}
    for k in range(n_lags):
        for t in returns.columns:
            cols[f"{t}_lag{k}"] = returns[t].shift(k)
        cols[f"sector_lag{k}"] = sector.shift(k)
    X = pd.DataFrame(cols, index=returns.index)
    y = returns[target].shift(-1).rename(f"{target}_next")

    data = pd.concat([X, y], axis=1).dropna()
    return data.drop(columns=y.name), data[y.name]


def split(X: pd.DataFrame, y: pd.Series):
    """Chronological split. Never shuffled."""
    tr = X.index <= config.TRAIN_END
    va = (X.index > config.TRAIN_END) & (X.index <= config.VAL_END)
    te = X.index > config.VAL_END
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def check_no_lookahead(X: pd.DataFrame, y: pd.Series, returns: pd.DataFrame,
                       target: str = config.TARGET) -> None:
    """Fail loudly if a feature or the target is misaligned in time."""
    for col in X.columns:
        name, lag = col.rsplit("_lag", 1)
        if name == "sector":
            continue
        expected = returns[name].shift(int(lag)).reindex(X.index)
        assert np.allclose(X[col], expected), f"{col} is not the return of {name} at t-{lag}"
    expected_y = returns[target].shift(-1).reindex(X.index)
    assert np.allclose(y, expected_y), "target is not the return of t+1"
    # the target of day t must never appear among the features of day t
    for col in X.columns:
        assert not np.allclose(X[col].values, y.values), f"{col} equals the target"
