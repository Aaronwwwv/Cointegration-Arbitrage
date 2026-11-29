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


def build_dataset_v2(returns: pd.DataFrame, target: str = config.TARGET,
                     n_lags: int = config.N_LAGS) -> tuple[pd.DataFrame, pd.Series]:
    """Lagged returns from build_dataset plus engineered features, all computed from days <= t.

    Added columns:
      <TICKER>_mom5      sum of the last 5 log-returns (t-4..t), every ticker
      sector_mom5/20     same for the peer average (target excluded), 5 and 20 days
      <target>_vol20     standard deviation of the target's last 20 returns
      sector_vol20       standard deviation of the peer average's last 20 returns
      dispersion         cross-sectional standard deviation of the 10 returns on day t
      <target>_minus_sector_mom5   5-day relative performance of the target against its peers
    """
    X, y = build_dataset(returns, target, n_lags)
    peers = [c for c in returns.columns if c != target]
    sector = returns[peers].mean(axis=1)
    extra = {f"{t}_mom5": returns[t].rolling(5).sum() for t in returns.columns}
    extra.update({
        "sector_mom5": sector.rolling(5).sum(),
        "sector_mom20": sector.rolling(20).sum(),
        f"{target}_vol20": returns[target].rolling(20).std(),
        "sector_vol20": sector.rolling(20).std(),
        "dispersion": returns.std(axis=1),
        f"{target}_minus_sector_mom5": returns[target].rolling(5).sum() - sector.rolling(5).sum(),
    })
    data = pd.concat([X, pd.DataFrame(extra).reindex(X.index), y], axis=1).dropna()
    return data.drop(columns=y.name), data[y.name]


def check_truncation_invariance(returns: pd.DataFrame, builder, n_dates: int = 20,
                                seed: int = config.SEED) -> None:
    """Lookahead test that works for any feature.

    For a sample of days d, every return after d is replaced by random noise and the features are
    rebuilt. A feature row for day d that changes used information from after day d.
    (Version 1 of this test cut the data at d+1, which kept day d+1 and missed the most common
    leak, a feature equal to a return of d+1. See AI_AUDIT A04.)
    """
    X_full, _ = builder(returns)
    rng = np.random.default_rng(seed)
    dates = rng.choice(X_full.index[50:-50], size=n_dates, replace=False)
    for d in dates:
        noisy = returns.copy()
        after = noisy.index > d
        noisy.loc[after] = rng.normal(0, 0.02, size=(after.sum(), noisy.shape[1]))
        X_noisy, _ = builder(noisy)
        assert np.allclose(X_noisy.loc[d].values, X_full.loc[d].values), \
            f"feature row {pd.Timestamp(d).date()} uses data after that day"
