"""Model definitions for Step 4 (docs/decisions.md D23).

Every model exposes fit(X, y) and predict_proba(X) with classes in the order given at
construction, so train.py and evaluate.py treat them the same way.

    lookup    pitcher-by-count lookup (the baseline)
    nb        Naive Bayes over one-hot categories and binned numbers
    logreg    multinomial logistic regression
    tree      single decision tree
    forest    random forest
    lgbm      LightGBM (main approach)
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

MODEL_NAMES = ["lookup", "nb", "logreg", "tree", "forest", "lgbm"]


class PitcherCountLookup:
    """Each pitcher's historical label frequencies in the current count, shrunk toward
    his frequencies over all counts: (n_count * p_count + k * p_pitcher) / (n_count + k)."""

    def __init__(self, classes, k: float = 20.0, pseudo: float = 0.5):
        self.classes = list(classes)
        self.k = k
        self.pseudo = pseudo

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = pd.DataFrame({"pitcher": X["pitcher_id"].to_numpy(), "count": X["count"].to_numpy(),
                           "y": pd.Categorical(y.to_numpy(), categories=self.classes)})
        overall = pd.crosstab(df["pitcher"], df["y"], dropna=False).reindex(columns=self.classes, fill_value=0)
        overall = overall + self.pseudo
        self.pitcher_ = overall.div(overall.sum(axis=1), axis=0)
        self.by_count_ = (pd.crosstab([df["pitcher"], df["count"]], df["y"], dropna=False)
                          .reindex(columns=self.classes, fill_value=0))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([X["pitcher_id"].to_numpy(), X["count"].to_numpy()])
        counts = self.by_count_.reindex(idx, fill_value=0).to_numpy(dtype=float)
        prior = self.pitcher_.reindex(X["pitcher_id"].to_numpy()).to_numpy()
        n = counts.sum(axis=1, keepdims=True)
        return (counts + self.k * prior) / (n + self.k)


def _preprocessor(kind: str, cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    impute = SimpleImputer(strategy="median")
    if kind == "onehot":      # logistic regression
        num = make_pipeline(impute, StandardScaler())
        cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    elif kind == "binned":    # Naive Bayes: every column becomes one-hot counts
        num = make_pipeline(impute, KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile",
                                                     quantile_method="averaged_inverted_cdf"))
        cat = OneHotEncoder(handle_unknown="ignore")
    else:                     # trees: integer codes
        num = impute
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("cat", cat, cat_cols), ("num", num, num_cols)])


class SklearnModel:
    """A scikit-learn classifier behind the preprocessing it needs."""

    def __init__(self, name: str, classes, cat_cols, num_cols, params: dict | None = None):
        self.classes = list(classes)
        estimator, kind = {
            "nb": (MultinomialNB(alpha=1.0), "binned"),
            "logreg": (LogisticRegression(C=1.0, max_iter=500), "onehot"),
            "tree": (DecisionTreeClassifier(max_depth=10, min_samples_leaf=200, random_state=0), "ordinal"),
            "forest": (RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_features="sqrt",
                                              n_jobs=-1, random_state=0), "ordinal"),
        }[name]
        estimator.set_params(**(params or {}))  # hyperparameter overrides (tune.py)
        self.pipe = Pipeline([("prep", _preprocessor(kind, cat_cols, num_cols)), ("model", estimator)])

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        proba = self.pipe.predict_proba(X)
        order = [list(self.pipe.classes_).index(c) if c in self.pipe.classes_ else None for c in self.classes]
        out = np.zeros((len(X), len(self.classes)))
        for j, i in enumerate(order):
            if i is not None:
                out[:, j] = proba[:, i]
        return out


class LightGBMModel:
    """LightGBM with native categorical features and early stopping on validation log loss."""

    DEFAULTS = {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100, "subsample": 0.8,
                "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}

    def __init__(self, classes, cat_cols, num_cols, n_estimators: int | None = None,
                 params: dict | None = None):
        self.classes = list(classes)
        self.cat_cols, self.num_cols = cat_cols, num_cols
        self.n_estimators = n_estimators  # fixed tree count (phase 2, D28); None = early stopping
        self.params = {**self.DEFAULTS, **(params or {})}  # overrides come from tune.py

    def _frame(self, X):
        df = X[self.cat_cols + self.num_cols].copy()
        for c in self.cat_cols:
            df[c] = pd.Categorical(df[c].astype(str), categories=self.categories_[c])
        return df

    def fit(self, X, y, X_val=None, y_val=None):
        self.categories_ = {c: sorted(X[c].astype(str).unique()) for c in self.cat_cols}
        code = {c: i for i, c in enumerate(self.classes)}
        self.model = lgb.LGBMClassifier(
            objective="multiclass", **self.params,
            n_estimators=self.n_estimators or 3000, verbose=-1, random_state=0)
        kwargs = {}
        if self.n_estimators is None:
            kwargs = {"eval_X": (self._frame(X_val),), "eval_y": (y_val.map(code),),
                      "callbacks": [lgb.early_stopping(50, verbose=False)]}
        self.model.fit(self._frame(X), y.map(code), **kwargs)
        self.best_iteration_ = self.model.best_iteration_ or self.model.n_estimators
        return self

    def predict_proba(self, X) -> np.ndarray:
        proba = self.model.predict_proba(self._frame(X), num_iteration=self.best_iteration_)
        out = np.zeros((len(X), len(self.classes)))
        out[:, self.model.classes_] = proba
        return out
