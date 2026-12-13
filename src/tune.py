"""Hyperparameter search on the validation set (phase 1 only; the test set is never read).

Each model is trained on the training split and scored on validation log loss, for both
targets. Search spaces follow the course material:

    lookup   shrinkage k toward the pitcher's overall mix
    nb       Laplace smoothing alpha
    logreg   regularization strength C (L06-L07: smaller C = stronger L2 penalty)
    tree     depth and minimum leaf size (L12: when to stop splitting)
    forest   minimum leaf size and features per split (L13)
    lgbm     random search over learning rate, tree size, leaf size, L2 penalty and row /
             column subsampling (L13 boosting with small trees; L17 learning rate vs number
             of steps; L16 random dropping as regularization); trees set by early stopping
    shrink   strength m of the history shrinkage toward league rates (D25), scaled by a
             common factor and scored with the default LightGBM

Usage (from the project folder):
    python src/tune.py                      # every search, both targets
    python src/tune.py --only lookup lgbm   # a subset
Output: results/tuning.csv (one row per setting; appended as runs finish)
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd

import features
from common import POSTSEASON, PROCESSED_DIR, REGULAR, RESULTS_DIR, ZONES
from curate import load_raw
from evaluate import score
from features import CATEGORICAL, feature_groups
from models import LightGBMModel, PitcherCountLookup, SklearnModel
from train import arsenal_floor

OUT = RESULTS_DIR / "tuning.csv"
N_LGBM = 20  # random-search draws per target, plus the default setting

GRIDS = {
    "lookup": [{"k": k} for k in (2, 5, 10, 20, 50, 100, 200)],
    "nb": [{"alpha": a} for a in (0.1, 1.0, 10.0)],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "tree": [{"max_depth": d, "min_samples_leaf": l} for d in (6, 10, 14, 20) for l in (50, 200, 1000)],
    "forest": [{"min_samples_leaf": l, "max_features": f} for l in (10, 50, 200) for f in ("sqrt", 0.3, 0.6)],
}
LGBM_SPACE = {
    "learning_rate": [0.02, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63, 127, 255],
    "min_child_samples": [20, 100, 300, 1000],
    "reg_lambda": [0.0, 1.0, 10.0, 50.0],
    "colsample_bytree": [0.5, 0.8, 1.0],
    "subsample": [0.6, 0.8, 1.0],
}
SHRINK_SCALES = [0.0, 0.25, 1.0, 4.0, 16.0]  # multiplies every m in features.py; 0 = no shrinkage
DEFAULTS = {"lookup": {"k": 20}, "nb": {"alpha": 1.0}, "logreg": {"C": 1.0},
            "tree": {"max_depth": 10, "min_samples_leaf": 200},
            "forest": {"min_samples_leaf": 50, "max_features": "sqrt"},
            "lgbm": {}, "shrink": {"scale": 1.0}}


def lgbm_draws(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    draws = [{}]  # the current default setting first
    while len(draws) < n + 1:
        d = {k: rng.choice(v) for k, v in LGBM_SPACE.items()}
        if d not in draws:
            draws.append(d)
    return draws


def fit_score(name: str, params: dict, target: str, train: pd.DataFrame, val: pd.DataFrame,
              columns: list[str]) -> dict:
    col = "label_type" if target == "type" else "zone"
    classes = train[col].value_counts().index.tolist() if target == "type" else ZONES
    cats = [c for c in columns if c in CATEGORICAL]
    nums = [c for c in columns if c not in CATEGORICAL]
    start = time.time()
    if name == "lookup":
        model = PitcherCountLookup(classes, **params).fit(train, train[col])
    elif name in ("lgbm", "shrink"):
        model = LightGBMModel(classes, cats, nums, params={} if name == "shrink" else params)
        model.fit(train[columns], train[col], val[columns], val[col])
    else:
        model = SklearnModel(name, classes, cats, nums, params=params).fit(train[columns], train[col])
    proba = model.predict_proba(val[columns])
    if target == "type":
        allowed = train.groupby("pitcher_id")["label_type"].agg(set).to_dict()
        proba = arsenal_floor(proba, val["pitcher_id"], allowed, classes)
    y = np.array([classes.index(v) for v in val[col]])
    row = {"model": name, "target": target, "params": json.dumps(params, sort_keys=True),
           "default": params == DEFAULTS[name], "seconds": round(time.time() - start, 1),
           **score(proba, y, target)}
    if name in ("lgbm", "shrink"):
        row["trees"] = model.best_iteration_
    return row


COLUMNS = ["model", "target", "params", "default", "seconds", "log_loss", "top1", "top2", "top3",
           "ece", "trees"]


def record(row: dict) -> None:
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    print(shown, flush=True)


def shrink_features(scale: float, raw, pitches, all_pitches) -> pd.DataFrame:
    """Rebuild the features with every shrinkage strength m multiplied by `scale`."""
    base = {k: getattr(features, k) for k in ("M_USAGE", "M_STRIKEOUT", "M_CHASE", "M_WHIFF")}
    try:
        for k, v in base.items():
            setattr(features, k, v * scale)
        return features.build(pitches, all_pitches, raw)
    finally:
        for k, v in base.items():
            setattr(features, k, v)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter search on validation.")
    choices = ["lookup", "nb", "logreg", "tree", "forest", "lgbm", "shrink"]
    parser.add_argument("--only", nargs="+", default=choices, choices=choices)
    args = parser.parse_args()

    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    train, val = f[f["split"] == "train"], f[f["split"] == "val"]
    columns = [c for g in feature_groups(f.columns).values() for c in g]
    print(f"train {len(train):,}  val {len(val):,}  features {len(columns)}  ->  {OUT}", flush=True)

    for name in [n for n in choices if n in args.only and n in GRIDS]:
        for params in GRIDS[name]:
            for target in ("type", "zone"):
                record(fit_score(name, params, target, train, val, columns))

    if "lgbm" in args.only:
        for params in lgbm_draws(N_LGBM):
            for target in ("type", "zone"):
                record(fit_score("lgbm", params, target, train, val, columns))

    if "shrink" in args.only:
        pitches = pd.read_parquet(PROCESSED_DIR / "pitches.parquet")
        all_pitches = pd.read_parquet(PROCESSED_DIR / "all_pitches.parquet")
        raw = load_raw()
        raw = raw[raw["game_type"].isin([REGULAR, *POSTSEASON])].drop_duplicates(features.KEY)
        for scale in SHRINK_SCALES:
            g = shrink_features(scale, raw, pitches, all_pitches)
            tr, va = g[g["split"] == "train"], g[g["split"] == "val"]
            for target in ("type", "zone"):
                record(fit_score("shrink", {"scale": scale}, target, tr, va, columns))


if __name__ == "__main__":
    main()
