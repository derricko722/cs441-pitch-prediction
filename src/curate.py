"""Step 2: clean the raw pitches, choose the pitchers, and assign time-based splits.

Splits (by date, never shuffled)
    train  2023-2025 regular seasons
    val    2026 regular season through Jul 12 (last games before the All-Star break)
    test   2026 regular season from Jul 16
    post   2026 postseason

Pitcher pools (chosen using pre-test data only)
    core   starters with >= 2,000 regular-season pitches and >= 4 pitch types
           (each >= 3% usage) in every season 2023-2025, who were still starting
           in the first half of 2026. This is the main experiment.
    broad  every pitcher with >= 1,000 pre-test pitches (train + val). Few core starters pitch
           in the postseason, so the postseason subset uses this wider pool.

Every rule here comes from notebooks/01_data_exploration.ipynb and is logged in
docs/decisions.md (D07-D17).

Outputs
    data/processed/pitches.parquet      clean pitches for broad-pool pitchers (model data)
    data/processed/all_pitches.parquet  clean pitches for all pitchers (batter stats, Step 3)
    results/curation_counts.csv         rows removed by each filter
    results/pitcher_pool.csv            every broad-pool pitcher and why he is (not) in core
    results/split_counts.csv            pitches and pitchers per split and pool
"""

from __future__ import annotations

import pandas as pd

from common import (
    EVAL_SEASON, OTHER, POSTSEASON, PROCESSED_DIR, RARE_TYPE_SHARE, RAW_COLUMNS, RAW_DIR,
    REGULAR, RESULTS_DIR, TEST_START, TRAIN_SEASONS, VAL_END, ZONES,
)

CORE_MIN_PER_SEASON = 2000
CORE_MIN_TYPES = 4
CORE_MIN_VAL_PITCHES = 250    # active in the first half of 2026 (3-4 starts)...
CORE_MIN_VAL_PER_GAME = 60    # ...as a starter (average pitches per appearance)
BROAD_MIN_PRE_TEST = 1000


def load_raw() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("statcast_*.parquet"))
    if not files:
        raise SystemExit("no raw files found; run src/download.py first")
    frames = [pd.read_parquet(f, columns=RAW_COLUMNS) for f in files]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply each filter in turn and record how many rows it removed."""
    log = [{"step": "raw pitches", "removed": 0, "rows": len(df)}]

    def keep(mask: pd.Series, step: str) -> None:
        nonlocal df
        before = len(df)
        df = df[mask]
        log.append({"step": step, "removed": before - len(df), "rows": len(df)})

    keep(~df.duplicated(["game_pk", "at_bat_number", "pitch_number"]), "duplicate pitches")
    keep(df["game_type"].isin([REGULAR, *POSTSEASON]), "spring training / exhibition games")
    keep(~df["description"].isin(["automatic_ball", "automatic_strike"]),
         "pitch-clock automatic balls/strikes")
    keep(~df["pitch_type"].isin(["PO", "IN"]), "pitchouts / intentional balls")
    keep(df["pitch_type"].notna() & df["zone"].notna(), "missing pitch type or zone")
    keep(df["zone"].isin(ZONES), "invalid zone")
    return df.reset_index(drop=True), log


def assign_split(df: pd.DataFrame) -> pd.Series:
    split = pd.Series(pd.NA, index=df.index, dtype="string")
    regular = df["game_type"] == REGULAR
    is_2026 = df["game_year"] == EVAL_SEASON
    split[regular & df["game_year"].isin(TRAIN_SEASONS)] = "train"
    split[regular & is_2026 & (df["game_date"] <= VAL_END)] = "val"
    split[regular & is_2026 & (df["game_date"] >= TEST_START)] = "test"
    split[df["game_type"].isin(POSTSEASON) & is_2026] = "post"
    return split  # NA = 2023-2025 postseason; not used


def count_types(pitch_types: pd.Series) -> int:
    """Number of pitch types thrown at least RARE_TYPE_SHARE of the time."""
    share = pitch_types.value_counts(normalize=True)
    return int((share >= RARE_TYPE_SHARE).sum())


def select_pools(df: pd.DataFrame) -> pd.DataFrame:
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    per_season = (train.groupby(["pitcher", "game_year"]).size().unstack(fill_value=0)
                  .reindex(columns=list(TRAIN_SEASONS), fill_value=0))
    types = (train.groupby(["pitcher", "game_year"])["pitch_type"].agg(count_types)
             .unstack(fill_value=0).reindex(columns=list(TRAIN_SEASONS), fill_value=0))
    val_n = val.groupby("pitcher").size()
    val_games = val.groupby("pitcher")["game_pk"].nunique()

    pool = pd.DataFrame({
        "name": df.groupby("pitcher")["player_name"].last(),
        "train_pitches": train.groupby("pitcher").size(),
        "pre_test_pitches": train.groupby("pitcher").size().add(val_n, fill_value=0),
        "min_season_pitches": per_season.min(axis=1),
        "min_season_types": types.min(axis=1),
        "val_pitches": val_n,
        "val_pitches_per_game": (val_n / val_games).round(1),
    }).fillna(0)
    pool = pool[pool["pre_test_pitches"] >= BROAD_MIN_PRE_TEST].copy()
    pool["core"] = (
        (pool["min_season_pitches"] >= CORE_MIN_PER_SEASON)
        & (pool["min_season_types"] >= CORE_MIN_TYPES)
        & (pool["val_pitches"] >= CORE_MIN_VAL_PITCHES)
        & (pool["val_pitches_per_game"] >= CORE_MIN_VAL_PER_GAME)
    )
    return pool


def build_labels(df: pd.DataFrame) -> pd.Series:
    """Each pitcher's arsenal comes from all pre-test data (train + val): types he
    throws >= 3% of the time keep their name, everything else becomes OTHER.
    A pitch first added after the All-Star break therefore appears as OTHER."""
    pre_test = df[df["split"].isin(["train", "val"])]
    share = pre_test.groupby("pitcher")["pitch_type"].value_counts(normalize=True)
    arsenal = set(share[share >= RARE_TYPE_SHARE].index)
    labels = [pt if (p, pt) in arsenal else OTHER for p, pt in zip(df["pitcher"], df["pitch_type"])]
    return pd.Series(labels, index=df.index)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df, log = clean(load_raw())
    df["split"] = assign_split(df)
    before = len(df)
    df = df[df["split"].notna()].copy()
    log.append({"step": "2023-2025 postseason (not used)", "removed": before - len(df), "rows": len(df)})

    # All pitchers: Step 3 computes batter tendencies against every pitcher.
    df.to_parquet(PROCESSED_DIR / "all_pitches.parquet", index=False)

    pool = select_pools(df)
    before = len(df)
    df = df[df["pitcher"].isin(pool.index)].copy()
    log.append({"step": f"pitchers with < {BROAD_MIN_PRE_TEST:,} pre-test pitches",
                "removed": before - len(df), "rows": len(df)})
    df["core"] = df["pitcher"].isin(pool.index[pool["core"]])
    df["label_type"] = build_labels(df)
    df["zone"] = df["zone"].astype(int)
    df.to_parquet(PROCESSED_DIR / "pitches.parquet", index=False)

    log_df = pd.DataFrame(log)
    log_df.to_csv(RESULTS_DIR / "curation_counts.csv", index=False)
    pool.sort_values(["core", "train_pitches"], ascending=False).to_csv(RESULTS_DIR / "pitcher_pool.csv")
    counts = (df.assign(pool=df["core"].map({True: "core", False: "broad only"}))
              .groupby(["split", "pool"])
              .agg(pitches=("pitch_type", "size"), pitchers=("pitcher", "nunique")))
    counts.to_csv(RESULTS_DIR / "split_counts.csv")

    print(log_df.to_string(index=False))
    print(f"\ncore pitchers: {int(pool['core'].sum())}   broad pitchers: {len(pool)}\n")
    print(counts.to_string())
    core_train = df[df["core"] & (df["split"] == "train")]
    print("\ncore training labels (share):")
    print(core_train["label_type"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
