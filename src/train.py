"""Step 4: train every model on the training split and predict the validation split.

This is phase 1 of the two-phase protocol (D28): features and hyperparameters are chosen
on validation. Phase 2 (refit on train + validation, score the test set once) comes later.

Two targets, one model each (D29): "type" (label_type) and "zone".
Pitch types outside a pitcher's arsenal get a small floor probability and the rest is
renormalized (proposal 3d); the arsenal here is the labels he threw in the training split.

Usage (from the project folder):
    python src/train.py                       # all models, both targets
    python src/train.py --models lookup lgbm  # a subset
    python src/train.py --ablation            # LightGBM feature-group ablation (D31)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, ZONES
from evaluate import PRED_DIR, score
from features import CATEGORICAL, feature_groups
from models import MODEL_NAMES, LightGBMModel, PitcherCountLookup, SklearnModel

FLOOR = 1e-3  # probability for a pitch type outside the pitcher's arsenal
ABLATION_STEPS = {  # D31: each step adds feature groups to the previous one
    "a": ["count_pitcher"],
    "b": ["count_pitcher", "situation"],
    "c": ["count_pitcher", "situation", "sequence"],
    "d": ["count_pitcher", "situation", "sequence", "history"],
}


def arsenal_floor(proba: np.ndarray, pitchers: pd.Series, allowed: dict, classes: list[str]) -> np.ndarray:
    mask = np.array([[c in allowed.get(p, ()) for c in classes] for p in pitchers])
    out = np.where(mask, proba, 0.0)
    out = out / out.sum(axis=1, keepdims=True).clip(min=1e-12) * (1 - FLOOR * (~mask).sum(axis=1, keepdims=True))
    return np.where(mask, out, FLOOR)


def make_model(name: str, classes, columns: list[str]):
    cats = [c for c in columns if c in CATEGORICAL]
    nums = [c for c in columns if c not in CATEGORICAL]
    if name == "lookup":
        return PitcherCountLookup(classes)
    if name == "lgbm":
        return LightGBMModel(classes, cats, nums)
    return SklearnModel(name, classes, cats, nums)


def run(name: str, target: str, train: pd.DataFrame, val: pd.DataFrame, columns: list[str],
        tag: str | None = None) -> dict:
    col = "label_type" if target == "type" else "zone"
    classes = (train[col].value_counts().index.tolist() if target == "type" else ZONES)
    y_train, y_val = train[col], val[col]

    start = time.time()
    model = make_model(name, classes, columns)
    if name == "lgbm":
        model.fit(train[columns], y_train, val[columns], y_val)
    else:
        model.fit(train[columns], y_train)
    proba = model.predict_proba(val[columns])
    if target == "type":
        allowed = train.groupby("pitcher_id")["label_type"].agg(set).to_dict()
        proba = arsenal_floor(proba, val["pitcher_id"], allowed, classes)
    seconds = time.time() - start

    y = np.array([classes.index(v) for v in y_val])
    label = tag or name
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED_DIR / f"val_{target}_{label}.npz", proba=proba, y=y,
                        classes=np.array(classes, dtype=object), target=target, model=label)
    extra = {"trees": model.best_iteration_} if name == "lgbm" else {}
    result = {"target": target, "model": label, "seconds": round(seconds, 1), **score(proba, y, target), **extra}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models (phase 1: train -> validation).")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--targets", nargs="+", default=["type", "zone"], choices=["type", "zone"])
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    train, val = f[f["split"] == "train"], f[f["split"] == "val"]
    groups = feature_groups(f.columns)
    all_columns = [c for g in groups.values() for c in g]
    print(f"train {len(train):,}  val {len(val):,}  features {len(all_columns)}")

    for target in args.targets:
        if args.ablation:
            for step, names in ABLATION_STEPS.items():
                cols = [c for g in names for c in groups[g]]
                run("lgbm", target, train, val, cols, tag=f"lgbm_step_{step}")
        else:
            for name in args.models:
                run(name, target, train, val, all_columns)


if __name__ == "__main__":
    main()
