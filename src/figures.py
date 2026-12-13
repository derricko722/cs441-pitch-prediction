"""Step 7: figures and example predictions for the report and the video.

Reads the outputs of test.py (and train.py / evaluate.py for validation numbers) and writes
PNG figures to results/figures/ plus a small table of example predictions.

    fig1_models.png       test log-loss improvement over the lookup, every model, both targets
    fig2_ablation.png     feature-group ablation (test bars, validation markers)
    fig3_reliability.png  calibration: predicted confidence vs actual accuracy
    fig4_subsets.png      LightGBM vs lookup on each evaluation subset, with 95% bootstrap intervals
    fig5_pitchers.png     per-pitcher test log loss (predictability score), LightGBM vs lookup
    examples.csv          a few test pitches with the model's top-3 pitch types (input/output examples)

Usage (from the project folder, after src/test.py):
    python src/figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RESULTS_DIR
from evaluate import PRED_DIR

FIG_DIR = RESULTS_DIR / "figures"

# Colors: one highlight (LightGBM), one comparison (lookup), the rest muted.
MAIN = "#2a78d6"      # LightGBM
BASE = "#eb6834"      # pitcher-by-count lookup
MUTED = "#b9b8b2"     # other models
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e0"

NAMES = {"lookup": "Lookup (baseline)", "nb": "Naive Bayes", "logreg": "Logistic regression",
         "tree": "Decision tree", "forest": "Random forest", "lgbm": "LightGBM"}
STEPS = {"lgbm_step_a": "A. count +\npitcher ID", "lgbm_step_b": "B. + situation,\nin-game",
         "lgbm_step_c": "C. + at-bat\nsequence", "lgbm": "D. + pitcher &\nbatter history"}
SUBSETS = {"all": "All test pitches", "two_strikes": "Two strikes", "high_leverage": "High leverage",
           "third_time_plus": "3rd time through+", "arsenal_change": "Arsenal changers",
           "postseason": "Postseason"}
TARGETS = {"type": "Pitch type (11 classes)", "zone": "Zone (13 classes)"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlelocation": "left", "axes.titlesize": 10,
    "axes.titlecolor": INK, "legend.frameon": False,
})


def load_metrics():
    test = pd.read_csv(RESULTS_DIR / "test_metrics.csv")
    val = pd.read_csv(RESULTS_DIR / "val_metrics.csv")
    sig = pd.read_csv(RESULTS_DIR / "significance.csv")
    return test, val, sig


def pct_of_lookup(sig_row, lookup_loss):
    """Convert a bootstrap log-loss difference (nats) into % of the lookup's log loss."""
    return 100 * np.array([sig_row["diff"], sig_row["ci_low"], sig_row["ci_high"]]) / lookup_loss


def lookup_loss(test, target, subset="all"):
    return test.query("target == @target and model == 'lookup' and subset == @subset")["log_loss"].item()


# ---------------------------------------------------------------- figure 1

def fig_models(test, sig):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    for ax, target in zip(axes, TARGETS):
        t = test.query("target == @target and subset == 'all' and model in @NAMES").copy()
        t = t.sort_values("vs_lookup_%")
        vals = t["vs_lookup_%"].to_numpy()
        floor = -15.0  # keep the axis readable; values below are labelled as off scale
        shown = np.maximum(vals, floor)
        colors = [MAIN if m == "lgbm" else BASE if m == "lookup" else MUTED for m in t["model"]]
        y = np.arange(len(t))
        ax.barh(y, shown, height=0.6, color=colors)
        row = sig.query("target == @target and better == 'lgbm' and than == 'lookup' "
                        "and subset == 'all' and metric == 'log_loss'").iloc[0]
        est, lo, hi = pct_of_lookup(row, lookup_loss(test, target))
        i = list(t["model"]).index("lgbm")
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], color=INK, capsize=3, linewidth=1)
        for yi, m, v, s in zip(y, t["model"], vals, shown):
            if v < floor:  # off scale: label inside the bar
                ax.text(floor + 0.4, yi, f"{v:+.0f}% (off scale)", va="center", ha="left", color="white", fontsize=8)
                continue
            end = max(s, hi) if m == "lgbm" else s  # LightGBM label goes past its whisker
            ax.text(end + (0.3 if s >= 0 else -0.3), yi, f"{v:+.1f}%", va="center",
                    ha="left" if s >= 0 else "right", color=INK, fontsize=8)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_yticks(y, [NAMES[m] for m in t["model"]])
        ax.set_xlim(floor - 6, max(vals.max(), 1) + 4)
        ax.set_title(TARGETS[target])
        ax.set_xlabel("log-loss improvement over lookup (%), test set")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Model comparison on the 2026 test period (whisker = 95% bootstrap interval, LightGBM vs lookup)",
                 x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_models.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2

def fig_ablation(test, val, sig):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    prev = {"lgbm_step_b": "lgbm_step_a", "lgbm_step_c": "lgbm_step_b", "lgbm": "lgbm_step_c"}
    for ax, target in zip(axes, TARGETS):
        models = list(STEPS)
        t = test.query("target == @target and subset == 'all'").set_index("model")
        v = val.query("target == @target and subset == 'all'").set_index("model")
        v_models = [m if m != "lgbm" else "lgbm_step_d" for m in models]
        x = np.arange(len(models))
        ax.bar(x, t.loc[models, "vs_lookup_%"], width=0.6, color=MAIN, label="test")
        ax.scatter(x, v.loc[v_models, "vs_lookup_%"], marker="_", s=300, color=INK, linewidth=2,
                   label="validation", zorder=3)
        for xi, m in zip(x, models):
            val_t = t.loc[m, "vs_lookup_%"]
            star = ""
            if m in prev:
                b = "lgbm_step_d" if m == "lgbm" else m
                row = sig.query("target == @target and better == @b and than == @prev[@m] "
                                "and subset == 'all' and metric == 'log_loss'")
                star = " *" if len(row) and row.iloc[0]["significant"] else ""
            top = max(val_t, v.loc["lgbm_step_d" if m == "lgbm" else m, "vs_lookup_%"], 0)  # clear the validation tick
            ax.text(xi, top + 0.03 * ax.get_ylim()[1], f"{val_t:.1f}%{star}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(x, [STEPS[m] for m in models], fontsize=8)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.15)
        ax.set_title(TARGETS[target])
        ax.set_ylabel("log-loss improvement\nover lookup (%)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Feature-group ablation (LightGBM, cumulative groups; * = significant gain over the previous step)", x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3

def reliability(proba, y, bins=15, min_count=50):
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    which = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rows = [(conf[which == b].mean(), correct[which == b].mean()) for b in range(bins)
            if (which == b).sum() >= min_count]
    return np.array(rows)


def fig_reliability(test):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, target in zip(axes, TARGETS):
        regular = None
        for model, color in (("lookup", BASE), ("lgbm", MAIN)):
            d = np.load(PRED_DIR / f"test_{target}_{model}.npz", allow_pickle=True)
            regular = d["split"] == "test"
            r = reliability(d["proba"][regular], d["y"][regular])
            e = test.query("target == @target and model == @model and subset == 'all'")["ece"].item()
            ax.plot(r[:, 0], r[:, 1], marker="o", markersize=4, linewidth=2, color=color,
                    label=f"{NAMES[model]} (ECE {e:.3f})")
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, hi], [0, hi], linestyle="--", color=INK_2, linewidth=0.8, label="perfect calibration")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("predicted probability of top choice")
        ax.set_ylabel("actual accuracy")
        ax.set_title(TARGETS[target])
        ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Calibration on the test set (bins with >= 50 pitches)", x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_reliability.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4

def fig_subsets(test, sig):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    names = list(SUBSETS)
    for ax, target in zip(axes, TARGETS):
        for i, sub in enumerate(names):
            row = sig.query("target == @target and better == 'lgbm' and than == 'lookup' "
                            "and subset == @sub and metric == 'log_loss'").iloc[0]
            est, lo, hi = pct_of_lookup(row, lookup_loss(test, target, sub))
            filled = bool(row["significant"])
            ax.plot([lo, hi], [i, i], color=MAIN, linewidth=2)
            ax.plot(est, i, marker="o", markersize=7, color=MAIN,
                    markerfacecolor=MAIN if filled else "white", markeredgewidth=1.5)
            n = test.query("target == @target and model == 'lgbm' and subset == @sub")["n"].item()
            ax.text(hi + 0.4, i, f"n={n:,}", va="center", fontsize=7.5, color=INK_2)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_yticks(range(len(names)), [SUBSETS[s] for s in names])
        ax.set_title(TARGETS[target])
        ax.set_xlabel("LightGBM log-loss improvement over lookup (%)")
        ax.grid(axis="y", visible=False)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 + (x1 - x0) * 0.18)
    axes[0].invert_yaxis()  # shared y axis: invert once so "All" is on top
    fig.suptitle("Evaluation subsets: estimate and 95% game-level bootstrap interval "
                 "(filled = significant)", x=0.01, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_subsets.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 5 and examples

def test_rows() -> pd.DataFrame:
    """Test + postseason rows in the same order test.py used."""
    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    return f[f["split"].isin(["test", "post"])].reset_index(drop=True)


def per_pitch_loss(d):
    return -np.log(np.clip(d["proba"][np.arange(len(d["y"])), d["y"]], 1e-15, 1))


def fig_pitchers(ev):
    lg = np.load(PRED_DIR / "test_type_lgbm.npz", allow_pickle=True)
    lk = np.load(PRED_DIR / "test_type_lookup.npz", allow_pickle=True)
    assert (lg["game_pk"] == ev["game_pk"].to_numpy()).all(), "row order differs from test.py"
    df = pd.DataFrame({"name": ev["player_name"], "split": ev["split"],
                       "lgbm": per_pitch_loss(lg), "lookup": per_pitch_loss(lk)})
    df = df[df["split"] == "test"]
    p = df.groupby("name")[["lgbm", "lookup"]].mean().sort_values("lgbm")
    p.round(4).to_csv(RESULTS_DIR / "pitcher_predictability.csv")

    fig, ax = plt.subplots(figsize=(5.5, 6.5))
    y = np.arange(len(p))
    ax.hlines(y, p["lgbm"], p["lookup"], color=GRID, linewidth=2)
    ax.plot(p["lookup"], y, "o", markersize=5, color=BASE, label="Lookup (baseline)")
    ax.plot(p["lgbm"], y, "o", markersize=5, color=MAIN, label="LightGBM")
    ax.set_yticks(y, p.index, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("test log loss, pitch type (lower = more predictable)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.set_title("Predictability by pitcher (most predictable at top)", pad=22)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_pitchers.png")
    plt.close(fig)


def examples(ev, n_each=2, seed=0):
    """Example inputs and outputs for the report and the video: a confident hit, a two-strike
    pitch, and a miss, chosen at random within each kind (fixed seed)."""
    d = np.load(PRED_DIR / "test_type_lgbm.npz", allow_pickle=True)
    classes = list(d["classes"])
    proba, y = d["proba"], d["y"]
    top = np.argsort(-proba, axis=1)[:, :3]
    conf = proba.max(axis=1)
    hit = top[:, 0] == y
    regular = (ev["split"] == "test").to_numpy()
    rng = np.random.default_rng(seed)
    kinds = {"confident and right": regular & hit & (conf >= 0.6),
             "two strikes": regular & (ev["strikes"] == 2).to_numpy(),
             "wrong": regular & ~hit & (conf >= 0.4)}
    rows = []
    for kind, mask in kinds.items():
        for i in rng.choice(np.flatnonzero(mask), size=min(n_each, mask.sum()), replace=False):
            r = ev.iloc[i]
            runners = " ".join(b for b, c in (("1B", "on_1b"), ("2B", "on_2b"), ("3B", "on_3b")) if r[c] == 1) or "none"
            rows.append({"kind": kind, "pitcher": r["player_name"], "date": str(r["game_date"])[:10],
                         "inning": r["inning"], "count": r["count"], "outs": r["outs"], "runners on": runners,
                         "score diff": r["score_diff"], "previous pitch": f"{r['prev1_type']} ({r['prev1_result']})",
                         "actual": classes[y[i]],
                         "model top 3": ", ".join(f"{classes[j]} {proba[i, j]:.0%}" for j in top[i])})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "examples.csv", index=False)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    test, val, sig = load_metrics()
    ev = test_rows()
    fig_models(test, sig)
    fig_ablation(test, val, sig)
    fig_reliability(test)
    fig_subsets(test, sig)
    fig_pitchers(ev)
    examples(ev)
    print(f"figures written to {FIG_DIR}")
    print(pd.read_csv(RESULTS_DIR / "examples.csv").to_string(index=False))


if __name__ == "__main__":
    main()
