"""Forecast metrics with block-bootstrap confidence intervals.

Daily returns show volatility clustering, so errors are not independent.
A circular block bootstrap (blocks of 10 days) keeps that dependence when resampling.
"""
import numpy as np
from scipy import stats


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
