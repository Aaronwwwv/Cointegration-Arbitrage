"""Forecast metrics with block-bootstrap confidence intervals.

Daily returns show volatility clustering, so errors are not independent.
A circular block bootstrap (blocks of 10 days) keeps that dependence when resampling.
"""
import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def directional_accuracy(y, p):
    """Share of days where the predicted sign matches the realised sign.
    Days with a zero prediction or a zero return are excluded."""
    y, p = np.asarray(y), np.asarray(p)
    mask = (p != 0) & (y != 0)
    return float(np.mean(np.sign(y[mask]) == np.sign(p[mask]))) if mask.any() else float("nan")


def _block_indices(n, block, rng):
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return idx[:n]


def bootstrap_ci(metric, y, p, n_boot=2000, block=10, level=0.95, seed=42):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = [metric(y[i], p[i]) for i in (_block_indices(len(y), block, rng) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def mse_gain_vs(y, p_model, p_ref, n_boot=2000, block=10, seed=42):
    """MSE(ref) - MSE(model): positive means the model beats the reference.
    Returns the point estimate, a 95% block-bootstrap interval and the share of resamples <= 0."""
    y, a, b = map(np.asarray, (y, p_model, p_ref))
    d = (y - b) ** 2 - (y - a) ** 2
    rng = np.random.default_rng(seed)
    boots = np.array([d[_block_indices(len(d), block, rng)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), (float(lo), float(hi)), float(np.mean(boots <= 0))


def binomial_pvalue(y, p):
    """One-sided binomial test of directional accuracy against 50%."""
    y, p = np.asarray(y), np.asarray(p)
    mask = (p != 0) & (y != 0)
    hits = int(np.sum(np.sign(y[mask]) == np.sign(p[mask])))
    return float(stats.binomtest(hits, int(mask.sum()), 0.5, alternative="greater").pvalue)


def strategy_stats(position, asset_ret, cost_bps=5.0, legs=1, periods=252):
    """Daily P&L of holding `position` (decided at the close of t) over the return of t+1.

    position: array in [-1, 1]; asset_ret: log-return of t+1 for the traded asset or spread.
    Cost: cost_bps per unit of position change, per leg (one-way), charged on day t.
    Returns a dict of annualised statistics and the daily P&L.
    """
    position, asset_ret = np.asarray(position, float), np.asarray(asset_ret, float)
    turnover = np.abs(np.diff(np.concatenate([[0.0], position])))
    pnl = position * asset_ret - turnover * legs * cost_bps / 1e4
    ann_ret = pnl.mean() * periods
    ann_vol = pnl.std(ddof=1) * np.sqrt(periods)
    wealth = np.exp(np.cumsum(pnl))
    mdd = float(np.max(1 - wealth / np.maximum.accumulate(wealth)))
    return {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
            "max_drawdown": mdd, "avg_daily_turnover": turnover.mean()}, pnl


def sharpe_ci(pnl, n_boot=2000, block=10, seed=42, periods=252):
    pnl = np.asarray(pnl)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = pnl[_block_indices(len(pnl), block, rng)]
        vals.append(s.mean() / s.std(ddof=1) * np.sqrt(periods))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def diebold_mariano(y, p_model, p_ref, maxlags=None):
    """Diebold-Mariano test of equal squared-error loss, with a Newey-West (HAC) variance.

    d_t = (y_t - ref_t)^2 - (y_t - model_t)^2, positive when the model is better on day t.
    H0: E[d_t] = 0. H1 (one-sided): E[d_t] > 0, the model beats the reference.
    The HAC variance covers the heteroskedasticity of d_t (volatility clustering) and its autocorrelation,
    which comes mainly from persistent forecasts: against a zero reference, d_t = 2 y_t a_t - a_t^2.
    maxlags defaults to the Newey-West rule floor(4 (n/100)^(2/9)).
    Returns (mean of d, HAC t-statistic, one-sided p-value). If the two forecasts are identical
    (for example Lasso with every coefficient at 0 and the train mean), the test is undefined: (0, nan, nan).
    """
    y, a, b = map(np.asarray, (y, p_model, p_ref))
    d = (y - b) ** 2 - (y - a) ** 2
    if np.allclose(d, 0):
        return 0.0, float("nan"), float("nan")
    if maxlags is None:
        maxlags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    t = float(res.tvalues[0])
    return float(d.mean()), t, float(stats.norm.sf(t))


def holm(pvalues, alpha=0.05):
    """Holm-Bonferroni correction for a family of tests. NaN p-values are left out and returned as NaN.
    Returns (adjusted p-values, reject H0 at level alpha)."""
    p = np.asarray(pvalues, dtype=float)
    ok = ~np.isnan(p)
    adj, rej = np.full(p.shape, np.nan), np.zeros(p.shape, dtype=bool)
    if ok.any():
        rej[ok], adj[ok], _, _ = multipletests(p[ok], alpha=alpha, method="holm")
    return adj, rej
