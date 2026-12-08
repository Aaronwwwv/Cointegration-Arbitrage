"""Metrics for the model comparison of notebook 08: classification of the sign and risk of a trading rule."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             fbeta_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def sign_metrics(y_true_ret, score, proba=None):
    """Metrics for the direction of tomorrow's return. The positive class is an up day (return > 0).

    score: any number whose sign is the predicted direction (a return forecast, or a probability minus 0.5).
    proba: probability of an up day, if the model gives one (used for the Brier score).
    AUC uses `score` as a ranking; it is NaN when the score is constant.
    """
    y = (np.asarray(y_true_ret) > 0).astype(int)
    s = np.asarray(score, float)
    pred = (s > 0).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_up": precision_score(y, pred, zero_division=0),
        "recall_up": recall_score(y, pred, zero_division=0),
        "F1_up": f1_score(y, pred, zero_division=0),
        "F2_up": fbeta_score(y, pred, beta=2, zero_division=0),
        "MCC": matthews_corrcoef(y, pred) if len(set(pred)) > 1 else 0.0,
        "AUC": roc_auc_score(y, s) if np.ptp(s) > 0 else np.nan,
        "share_pred_up": float(pred.mean()),
    }
    out["Brier"] = brier_score_loss(y, proba) if proba is not None else np.nan
    return out


def risk_metrics(pnl, periods=252):
    """Sortino ratio and Calmar ratio of a daily log P&L (risk-free rate ignored)."""
    pnl = np.asarray(pnl, float)
    ann_ret = pnl.mean() * periods
    downside = np.sqrt(np.mean(np.minimum(pnl, 0) ** 2)) * np.sqrt(periods)
    wealth = np.exp(np.cumsum(pnl))
    mdd = float(np.max(1 - wealth / np.maximum.accumulate(wealth)))
    return {"sortino": ann_ret / downside if downside > 0 else np.nan,
            "calmar": ann_ret / mdd if mdd > 0 else np.nan,
            "hit_rate_days": float(np.mean(pnl > 0))}
