"""Walk-forward evaluation: refit at the start of each month on every row dated before that month."""
import numpy as np
import pandas as pd
from sklearn.base import clone


def walk_forward(model, X: pd.DataFrame, y: pd.Series, start: str, end: str,
                 freq: str = "MS", proba: bool = False) -> pd.Series:
    """Expanding-window forecasts for decision dates in [start, end].

    For each period beginning at p, the model is refitted on all rows with date < p
    and predicts the rows of that period. Hyperparameters are fixed (chosen beforehand).
    """
    out = []
    periods = pd.date_range(start, end, freq=freq)
    for i, p in enumerate(periods):
        stop = periods[i + 1] if i + 1 < len(periods) else pd.Timestamp(end) + pd.Timedelta(days=1)
        tr = X.index < p
        te = (X.index >= p) & (X.index < stop)
        if te.sum() == 0:
            continue
        m = clone(model).fit(X[tr], y[tr])
        pred = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
        out.append(pd.Series(pred, index=X.index[te]))
    return pd.concat(out)


def on_grid_edge(best_params: dict, grid: dict) -> list[str]:
    """Names of hyperparameters whose selected value is the smallest or largest numeric value of its grid.

    Grids of two values are checked too (version 1 required more than two values and missed them,
    see AI_AUDIT A07). Non-numeric entries such as "all" or layer tuples are ignored. When a grid
    holds a non-numeric entry beyond its numeric values (select__k = [5, 10, 20, "all"]), only the
    lower edge is flagged, because "all" is larger than every numeric k.
    """
    edges = []
    for k, v in best_params.items():
        values = list(grid.get(k, []))
        nums = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(nums) < 2 or not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        has_extra = len(nums) < len(values)
        if v == min(nums) or (v == max(nums) and not has_extra):
            edges.append(k)
    return edges
