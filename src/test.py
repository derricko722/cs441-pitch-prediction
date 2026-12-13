"""Step 6: phase 2 of the two-phase protocol (D28). Refit on train + validation, score the
test set once, and test which differences are statistically significant.

1. Tree counts. LightGBM is refit with the number of trees early stopping chose in phase 1
   (train -> validation), for the full model and for each ablation step. Phase 1 does not
   save these, so they are re-derived with the same deterministic run and cached in
   results/phase1_trees.json.
2. Refit every model (and every ablation step) on train + validation. Each pitcher's arsenal
   for the probability floor comes from train + validation (D16).
3. Score the 2026 test period: the regular season from Jul 16 and the postseason, on six
   subsets fixed before results are seen (proposal 4b, D17, D19).
4. Paired bootstrap over games: resample test games with replacement and recompute the
   difference between two models. Games, not pitches, are resampled because pitches in
   the same game are not independent. A difference is significant when its 95% interval
   excludes 0.

Outputs
    results/phase1_trees.json             tree counts from phase 1
    results/test_metrics.csv              every model x target x subset
    results/significance.csv              bootstrap intervals for the model comparisons
    data/processed/predictions/test_*.npz test-set probabilities (for the figures)

Usage (from the project folder):
    python src/test.py
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RARE_TYPE_SHARE, RESULTS_DIR, ZONES
from evaluate import PRED_DIR, score, subsets as val_subsets
from features import CATEGORICAL, feature_groups
from models import MODEL_NAMES, LightGBMModel
from train import ABLATION_STEPS, arsenal_floor, make_model

TREES_FILE = RESULTS_DIR / "phase1_trees.json"
N_BOOT = 2000
SEED = 0


# ---------------------------------------------------------------- data and subsets

def arsenal_change_pitchers() -> set:
    """D19: core pitchers who, in 2026 before the All-Star break versus 2025, added a pitch
    (>= 3% now, < 3% before) or shifted any pitch's usage by >= 10 points. Pre-test data only."""
    p = pd.read_parquet(PROCESSED_DIR / "pitches.parquet", columns=["pitcher", "core", "split", "game_year", "pitch_type"])
    p = p[p["core"]]
    before = p[(p["split"] == "train") & (p["game_year"] == 2025)]
    after = p[p["split"] == "val"]
    u25 = before.groupby("pitcher")["pitch_type"].value_counts(normalize=True).unstack(fill_value=0)
    u26 = after.groupby("pitcher")["pitch_type"].value_counts(normalize=True).unstack(fill_value=0)
    u25, u26 = u25.align(u26, fill_value=0)
    added = ((u26 >= RARE_TYPE_SHARE) & (u25 < RARE_TYPE_SHARE)).any(axis=1)
    shifted = (u26 - u25).abs().max(axis=1) >= 0.10
    return set(u26.index[added | shifted])


def test_subsets(ev: pd.DataFrame, changers: set) -> dict[str, np.ndarray]:
    """Six subsets. The first five use the regular-season test period; the postseason is its own."""
    regular = (ev["split"] == "test").to_numpy()
    base = val_subsets(ev)  # all, two_strikes, high_leverage, third_time_plus
    masks = {name: m & regular for name, m in base.items()}
    masks["arsenal_change"] = ev["pitcher"].isin(changers).to_numpy() & regular
    masks["postseason"] = (ev["split"] == "post").to_numpy()
    return masks


# ---------------------------------------------------------------- phase 1 tree counts

def phase1_trees(train, val, groups) -> dict:
    cached = json.loads(TREES_FILE.read_text()) if TREES_FILE.exists() else {}
    for target in ("type", "zone"):
        col = "label_type" if target == "type" else "zone"
        classes = train[col].value_counts().index.tolist() if target == "type" else ZONES
        for step, names in ABLATION_STEPS.items():
            key = f"{target}_step_{step}"  # step d uses every feature group = the full model
            if key in cached:
                continue
            cols = [c for g in names for c in groups[g]]
            model = make_model("lgbm", classes, cols)
            model.fit(train[cols], train[col], val[cols], val[col])
            cached[key] = int(model.best_iteration_)
            print(f"phase 1 trees {key}: {cached[key]}", flush=True)
            TREES_FILE.write_text(json.dumps(cached, indent=2))
    return cached


# ---------------------------------------------------------------- phase 2 fit and predict

def fit_predict(name, target, pre, ev, cols, n_trees=None) -> tuple[np.ndarray, list]:
    col = "label_type" if target == "type" else "zone"
    classes = pre[col].value_counts().index.tolist() if target == "type" else ZONES
    if name == "lgbm":
        model = LightGBMModel(classes, *split_cols(cols), n_estimators=n_trees)
    else:
        model = make_model(name, classes, cols)
    model.fit(pre[cols], pre[col])
    proba = model.predict_proba(ev[cols])
    if target == "type":
        allowed = pre.groupby("pitcher_id")["label_type"].agg(set).to_dict()  # D16: train + val
        proba = arsenal_floor(proba, ev["pitcher_id"], allowed, classes)
    return proba, classes


def split_cols(cols):
    return [c for c in cols if c in CATEGORICAL], [c for c in cols if c not in CATEGORICAL]


# ---------------------------------------------------------------- bootstrap

def per_pitch(proba, y):
    p = np.clip(proba[np.arange(len(y)), y], 1e-15, 1.0)
    return -np.log(p), (proba.argmax(axis=1) == y).astype(float)


def paired_bootstrap(a, b, y, games, rng) -> dict:
    """Difference 'a better than b' for log loss (b - a) and top-1 (a - b), resampling games."""
    loss_a, hit_a = per_pitch(a, y)
    loss_b, hit_b = per_pitch(b, y)
    codes, g = np.unique(games, return_inverse=True)
    n_games = len(codes)
    sums = np.vstack([np.bincount(g, w, n_games) for w in (loss_b - loss_a, hit_a - hit_b, np.ones(len(y)))])
    draws = rng.multinomial(n_games, np.full(n_games, 1 / n_games), size=N_BOOT)  # game weights
    boot = draws @ sums.T                                    # (N_BOOT, 3)
    out = {"games": n_games}
    for i, metric in enumerate(("log_loss", "top1")):
        est = sums[i].sum() / sums[2].sum()
        dist = boot[:, i] / boot[:, 2]
        lo, hi = np.percentile(dist, [2.5, 97.5])
        out[metric] = (est, lo, hi)
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    train, val = f[f["split"] == "train"], f[f["split"] == "val"]
    pre = f[f["split"].isin(["train", "val"])]
    ev = f[f["split"].isin(["test", "post"])].reset_index(drop=True)
    groups = feature_groups(f.columns)
    all_cols = [c for g in groups.values() for c in g]
    changers = arsenal_change_pitchers()
    masks = test_subsets(ev, changers)
    print(f"train+val {len(pre):,}  test {masks['all'].sum():,}  post {masks['postseason'].sum():,}  "
          f"arsenal changers {len(changers)}")
    print({k: int(v.sum()) for k, v in masks.items()})

    trees = phase1_trees(train, val, groups)

    # Every model to refit: the six main models plus ablation steps a-c (step d = lgbm).
    runs = [(name, all_cols, trees if name == "lgbm" else None, name) for name in MODEL_NAMES]
    runs += [("lgbm", [c for g in ABLATION_STEPS[s] for c in groups[g]], trees, f"lgbm_step_{s}")
             for s in ("a", "b", "c")]

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    preds, rows = {}, []
    for target in ("type", "zone"):
        col = "label_type" if target == "type" else "zone"
        for name, cols, tr, label in runs:
            step = label[-1] if label.startswith("lgbm_step") else "d"
            n_trees = tr[f"{target}_step_{step}"] if tr else None
            start = time.time()
            proba, classes = fit_predict(name, target, pre, ev, cols, n_trees)
            y = np.array([classes.index(v) for v in ev[col]])
            preds[(target, label)] = (proba, y)
            np.savez_compressed(PRED_DIR / f"test_{target}_{label}.npz", proba=proba, y=y,
                                classes=np.array(classes, dtype=object), game_pk=ev["game_pk"].to_numpy(),
                                split=ev["split"].to_numpy(), target=target, model=label)
            for sub, m in masks.items():
                rows.append({"target": target, "model": label, "subset": sub, "n": int(m.sum()),
                             **score(proba[m], y[m], target)})
            print(f"{target:4s} {label:12s} {time.time() - start:6.1f}s  "
                  f"log loss {rows[-6]['log_loss']:.4f}  top1 {rows[-6]['top1']:.4f}", flush=True)
        preds[(target, "lgbm_step_d")] = preds[(target, "lgbm")]

    table = pd.DataFrame(rows)
    base = table[table["model"] == "lookup"].set_index(["target", "subset"])["log_loss"]
    table["vs_lookup_%"] = (1 - table["log_loss"] / table.set_index(["target", "subset"]).index.map(base)) * 100
    table.round(4).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)

    # Significance: LightGBM vs every other model on every subset; each ablation step vs the previous one.
    rng = np.random.default_rng(SEED)
    comparisons = [("lgbm", other) for other in MODEL_NAMES if other != "lgbm"]
    comparisons += [("lgbm_step_b", "lgbm_step_a"), ("lgbm_step_c", "lgbm_step_b"), ("lgbm_step_d", "lgbm_step_c")]
    sig = []
    games = ev["game_pk"].to_numpy()
    for target in ("type", "zone"):
        for a, b in comparisons:
            for sub, m in masks.items():
                pa, y = preds[(target, a)]
                pb, _ = preds[(target, b)]
                res = paired_bootstrap(pa[m], pb[m], y[m], games[m], rng)
                for metric in ("log_loss", "top1"):
                    est, lo, hi = res[metric]
                    sig.append({"target": target, "better": a, "than": b, "subset": sub, "games": res["games"],
                                "metric": metric, "diff": est, "ci_low": lo, "ci_high": hi,
                                "significant": bool(lo > 0 or hi < 0)})
    sig = pd.DataFrame(sig)
    sig.round(5).to_csv(RESULTS_DIR / "significance.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_rows", 300):
        for target in ("type", "zone"):
            t = table[(table["target"] == target) & (table["subset"] == "all")].drop(columns=["target", "subset"])
            print(f"\n=== {target}: test, all pitches ===")
            print(t.dropna(axis=1, how="all").round(4).to_string(index=False))
        print("\n=== significance, all pitches (diff > 0 means 'better' wins) ===")
        print(sig[sig["subset"] == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
