"""Step 5: score saved predictions on the validation set.

Metrics (proposal 3e): log loss (primary), top-k accuracy, and top-label expected calibration
error (ECE), for all pitches and for the evaluation subsets defined before results are seen.
The test set is not scored here: it is evaluated once, after phase 2 (D28).

Usage (from the project folder):
    python src/evaluate.py      # reads data/processed/predictions/, writes results/val_metrics.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RESULTS_DIR

PRED_DIR = PROCESSED_DIR / "predictions"
TOP_K = {"type": (1, 2), "zone": (1, 3)}


def log_loss(proba: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(proba[np.arange(len(y)), y], 1e-15, 1.0)
    return float(-np.log(p).mean())


def top_k(proba: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-proba, axis=1)[:, :k]
    return float((top == y[:, None]).any(axis=1).mean())


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Top-label ECE: |accuracy - confidence| of the most likely class, weighted over confidence bins."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def subsets(f: pd.DataFrame) -> dict[str, np.ndarray]:
    """Evaluation subsets from the proposal (4b) that exist on the validation split."""
    return {
        "all": np.ones(len(f), dtype=bool),
        "two_strikes": (f["strikes"] == 2).to_numpy(),
        "high_leverage": (((f["on_2b"] == 1) | (f["on_3b"] == 1)) & (f["score_diff"].abs() <= 2)).to_numpy(),
        "third_time_plus": (f["times_through_order"] >= 3).to_numpy(),
    }


def score(proba: np.ndarray, y: np.ndarray, target: str) -> dict[str, float]:
    row = {"log_loss": log_loss(proba, y)}
    for k in TOP_K[target]:
        row[f"top{k}"] = top_k(proba, y, k)
    row["ece"] = ece(proba, y)
    return row


def main() -> None:
    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    masks = subsets(f[f["split"] == "val"].reset_index(drop=True))
    rows = []
    for path in sorted(PRED_DIR.glob("val_*.npz")):
        saved = np.load(path, allow_pickle=True)
        target, model = str(saved["target"]), str(saved["model"])
        for name, mask in masks.items():
            rows.append({"target": target, "model": model, "subset": name, "n": int(mask.sum()),
                         **score(saved["proba"][mask], saved["y"][mask], target)})
    table = pd.DataFrame(rows)
    base = table[table["model"] == "lookup"].set_index(["target", "subset"])["log_loss"]
    table["vs_lookup_%"] = (1 - table["log_loss"] / table.set_index(["target", "subset"]).index.map(base)) * 100
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "val_metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for target in ("type", "zone"):
            t = table[table["target"] == target].drop(columns="target").dropna(axis=1, how="all")
            print(f"\n=== {target} (validation) ===")
            print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
