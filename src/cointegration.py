"""Rolling Engle-Granger pair selection with parameters frozen for each month."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def rolling_pair_signal(logp: pd.DataFrame, target: str, window: int = 252,
                        start: str = "2016-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """One row per trading day t in [start, end] (the last day is dropped: no t+1).

    At the first trading day of each month, the previous `window` days (strictly before that day)
    are used to pick the peer with the lowest Engle-Granger p-value and to estimate
    log P_target = a + b log P_peer, plus the mean and std of the residual. These values stay
    fixed for the whole month.
    """
    peers = [c for c in logp.columns if c != target]
    days = logp.loc[start:end].index
    month_starts = days.to_series().groupby(days.to_period("M")).first()
    out = []
    for p in month_starts:
        hist = logp.loc[:p].iloc[:-1].iloc[-window:]          # strictly before day p
        assert hist.index.max() < p and len(hist) == window
        best = None
        for peer in peers:
            pval = coint(hist[target], hist[peer], trend="c")[1]
            if best is None or pval < best[1]:
                best = (peer, pval)
        peer, pval = best
        b, a = np.polyfit(hist[peer], hist[target], 1)
        resid = hist[target] - a - b * hist[peer]
        mu, sd = resid.mean(), resid.std()
        month = logp.loc[p:].index
        month = month[month.to_period("M") == p.to_period("M")]
        spread = logp.loc[month, target] - a - b * logp.loc[month, peer]
        nxt = logp[[target, peer]].diff().shift(-1).loc[month]   # log-returns of t+1
        out.append(pd.DataFrame({
            "peer": peer, "p_value": pval, "bonferroni": pval < 0.05 / len(peers), "hedge_ratio": b,
            "z": (spread - mu) / sd,
            "spread_next": nxt[target] - b * nxt[peer],
        }, index=month))
    return pd.concat(out).dropna()
