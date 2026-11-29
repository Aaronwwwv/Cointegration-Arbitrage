"""Model factories shared by notebooks 03 to 06. Hyperparameters come from results/*.json."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from src.config import SEED


def linear(model, k):
    return Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_regression, k=k)), ("model", model)])


def make_regressor(name: str, p: dict):
    if name == "ridge":
        return linear(Ridge(alpha=p["model__alpha"]), p["select__k"])
    if name == "lasso":
        return linear(Lasso(alpha=p["model__alpha"], max_iter=20000), p["select__k"])
    if name == "linear_svr":
        return TransformedTargetRegressor(
            regressor=Pipeline([("scale", StandardScaler()),
                                ("model", LinearSVR(C=p["regressor__model__C"], epsilon=p["regressor__model__epsilon"],
                                                    random_state=SEED, max_iter=100000, dual="auto"))]),
            transformer=StandardScaler())
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1, **p)
    if name == "grad_boosting":
        return HistGradientBoostingRegressor(random_state=SEED, **p)
    if name == "mlp":
        return mlp_regressor(**p)
    raise ValueError(name)


def make_classifier(name: str, p: dict):
    if name == "logistic":
        return linear(LogisticRegression(C=p["model__C"], max_iter=5000), p["select__k"])
    if name == "grad_boosting_clf":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if name == "mlp_clf":
        return mlp_classifier(**p)
    raise ValueError(name)


def mlp_regressor(hidden=(32, 16), alpha=1e-2, max_iter=200):
    """Feed-forward network on standardised features and standardised target.

    early_stopping is off on purpose: scikit-learn would hold out a random (shuffled) 10% of the
    training rows, which mixes dates. The number of epochs is a hyperparameter chosen by
    time-series cross-validation instead.
    """
    net = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, max_iter=max_iter, early_stopping=False,
                       learning_rate_init=1e-3, random_state=SEED)
    return TransformedTargetRegressor(regressor=Pipeline([("scale", StandardScaler()), ("net", net)]),
                                      transformer=StandardScaler())


def mlp_classifier(hidden=(32, 16), alpha=1e-2, max_iter=200):
    net = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=max_iter, early_stopping=False,
                        learning_rate_init=1e-3, random_state=SEED)
    return Pipeline([("scale", StandardScaler()), ("net", net)])
