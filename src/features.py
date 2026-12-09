"""Step 3: build model features for the core pool.

Every feature uses only information known before the pitch is thrown
(docs/decisions.md D24-D31). Features come in five groups (D29):

    A  game situation   count, outs, runners, inning, score difference, handedness
    B  at-bat sequence  pitch number in the at-bat; type, zone and result of the 3 previous pitches
    C  in-game          pitcher's pitch count so far this game, times through the order
    D  pitcher history  pitcher ID, usage rate of each pitch type
    E  batter history   strikeout rate, chase rate, whiff rate against each pitch type

History features (D, E) are computed from games on earlier dates only (D24), accumulate
from the first day of data (D25), keep updating through validation and test (D26), and
are shrunk toward the league rate: (successes + m * league_rate) / (trials + m).

Inputs
    data/processed/pitches.parquet      from curate.py (labels, splits, core flag)
    data/processed/all_pitches.parquet  from curate.py (batter history over every pitcher)
    data/raw/                           automatic balls/strikes for the sequence features (D27)
Output
    data/processed/features.parquet     one row per core-pool pitch
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import POSTSEASON, PROCESSED_DIR, REGULAR
from curate import load_raw

KEY = ["game_pk", "at_bat_number", "pitch_number"]
AT_BAT = ["game_pk", "at_bat_number"]
AUTOMATIC = ["automatic_ball", "automatic_strike"]
SEQUENCE_DEPTH = 3  # D30

# Pitch types for the batter whiff rates (raw Statcast codes, each >= 1.8% of all pitches).
WHIFF_TYPES = ["FF", "SI", "SL", "CH", "CU", "ST", "FC", "KC", "FS"]
SWINGS = ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
          "foul_bunt", "missed_bunt", "bunt_foul_tip"]
WHIFFS = ["swinging_strike", "swinging_strike_blocked", "missed_bunt"]
STRIKEOUTS = ["strikeout", "strikeout_double_play"]

# Shrinkage strength m, in trials (D25). Fixed for now; to be tuned on validation.
M_USAGE = 50     # pitches
M_STRIKEOUT = 50  # plate appearances
M_CHASE = 100    # pitches outside the zone
M_WHIFF = 30     # swings against one pitch type

# Columns of each feature group, in ablation order (D31). Step (a) is "count" + "pitcher".
CATEGORICAL = ["count", "pitcher_id", "p_throws", "stand"] + [
    f"prev{k}_{part}" for k in range(1, SEQUENCE_DEPTH + 1) for part in ("type", "zone", "result")]


def feature_groups(columns) -> dict[str, list[str]]:
    """Feature columns by group, read from the built table so the usage columns match its labels."""
    seq = ["pitch_number"] + [f"prev{k}_{part}" for k in range(1, SEQUENCE_DEPTH + 1)
                              for part in ("type", "zone", "result")]
    return {
        "count_pitcher": ["count", "pitcher_id"],
        "situation": ["outs", "on_1b", "on_2b", "on_3b", "inning", "score_diff", "p_throws", "stand",
                      "game_pitch_count", "times_through_order"],
        "sequence": seq,
        "history": [c for c in columns if c.startswith(("usage_", "bat_"))],
    }


def before_each_date(daily: pd.DataFrame, entity: str | None) -> pd.DataFrame:
    """Turn per-day sums into sums over all strictly earlier dates (D24).

    `daily` is indexed by (entity, game_date), or by game_date alone when entity is None,
    and sorted by date within each entity."""
    if entity is None:
        return daily.cumsum() - daily
    return daily.groupby(level=entity).cumsum() - daily


def shrink(successes, trials, league_rate, m: float):
    return (successes + m * league_rate) / (trials + m)


def pitcher_history(pitches: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Usage rate of each label per (pitcher, game_date), from earlier dates only."""
    counts = (pd.crosstab([pitches["pitcher"], pitches["game_date"]], pitches["label_type"])
              .reindex(columns=labels, fill_value=0).sort_index())
    mine = before_each_date(counts, "pitcher")
    league = before_each_date(counts.groupby(level="game_date").sum().sort_index(), None)
    league_rate = league.div(league.sum(axis=1), axis=0)  # NaN on the first day of data
    rate = league_rate.reindex(mine.index.get_level_values("game_date")).set_axis(mine.index)
    usage = shrink(mine, mine.sum(axis=1).to_numpy()[:, None], rate, M_USAGE)
    return usage.add_prefix("usage_").reset_index()


def batter_history(all_pitches: pd.DataFrame) -> pd.DataFrame:
    """Strikeout, chase and per-type whiff rates per (batter, game_date), from earlier dates only."""
    d = all_pitches
    swing = d["description"].isin(SWINGS)
    whiff = d["description"].isin(WHIFFS)
    outside = d["zone"] >= 11
    parts = {
        "pa": d["events"].notna(),
        "k": d["events"].isin(STRIKEOUTS),
        "out_zone": outside,
        "chase": outside & swing,
    }
    for t in WHIFF_TYPES:
        parts[f"sw_{t}"] = swing & (d["pitch_type"] == t)
        parts[f"wh_{t}"] = whiff & (d["pitch_type"] == t)
    flags = pd.DataFrame(parts).astype(int)
    flags[["batter", "game_date"]] = d[["batter", "game_date"]]
    daily = flags.groupby(["batter", "game_date"]).sum().sort_index()
    mine = before_each_date(daily, "batter")
    league = before_each_date(daily.groupby(level="game_date").sum().sort_index(), None)
    lg = league.reindex(mine.index.get_level_values("game_date")).set_axis(mine.index)

    out = pd.DataFrame(index=mine.index)
    out["bat_k_rate"] = shrink(mine["k"], mine["pa"], lg["k"] / lg["pa"], M_STRIKEOUT)
    out["bat_chase_rate"] = shrink(mine["chase"], mine["out_zone"], lg["chase"] / lg["out_zone"], M_CHASE)
    for t in WHIFF_TYPES:
        out[f"bat_whiff_{t}"] = shrink(mine[f"wh_{t}"], mine[f"sw_{t}"],
                                       lg[f"wh_{t}"] / lg[f"sw_{t}"], M_WHIFF)
    return out.reset_index()


def sequence_features(core: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Previous-pitch features within the at-bat, and the pitcher's pitch count this game.

    Built on the raw pitches so that events curate.py removes still count as the previous
    event: automatic balls/strikes appear as type "auto" (D27); pitchouts, untracked pitches
    and pitches by another pitcher earlier in the at-bat appear as type "unknown"."""
    seq = raw.merge(core[AT_BAT].drop_duplicates(), on=AT_BAT)
    seq = seq.merge(core[KEY + ["label_type"]], on=KEY, how="left").sort_values(KEY)
    auto = seq["description"].isin(AUTOMATIC)
    seq["type"] = seq["label_type"].fillna(pd.Series(np.where(auto, "auto", "unknown"), index=seq.index))
    seq["zone_str"] = seq["zone"].astype("string").fillna("unknown")
    seq.loc[auto, "zone_str"] = "auto"
    seq["result"] = seq["description"]

    grouped = seq.groupby(AT_BAT, sort=False)
    for k in range(1, SEQUENCE_DEPTH + 1):
        for src, name in (("type", "type"), ("zone_str", "zone"), ("result", "result")):
            seq[f"prev{k}_{name}"] = grouped[src].shift(k).fillna("none").astype(str)

    # Pitches thrown earlier in this game by the same pitcher (automatic balls/strikes are not pitches).
    thrown = seq[~auto].copy()
    thrown["game_pitch_count"] = thrown.groupby(["game_pk", "pitcher"]).cumcount()
    seq = seq.merge(thrown[KEY + ["game_pitch_count"]], on=KEY, how="left")

    cols = KEY + ["game_pitch_count"] + [c for c in seq.columns if c.startswith("prev")]
    return seq[cols]


def build(pitches: pd.DataFrame, all_pitches: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    core = pitches[pitches["core"]].copy()
    labels = core["label_type"].value_counts().index.tolist()

    f = core[KEY + ["game_date", "game_year", "split", "pitcher", "batter", "player_name",
                    "label_type", "zone"]].copy()
    f["count"] = core["balls"].astype(str) + "-" + core["strikes"].astype(str)
    f["pitcher_id"] = core["pitcher"].astype(str)
    f["outs"] = core["outs_when_up"]
    for base in ("on_1b", "on_2b", "on_3b"):
        f[base] = core[base].notna().astype(int)
    f["inning"] = core["inning"]
    f["score_diff"] = core["fld_score"] - core["bat_score"]
    f["p_throws"] = core["p_throws"]
    f["stand"] = core["stand"]
    f["times_through_order"] = core["n_thruorder_pitcher"].clip(upper=4)  # D13
    f["strikes"] = core["strikes"]  # kept for evaluation subsets (two-strike counts)

    f = f.merge(sequence_features(core, raw), on=KEY, how="left")
    f = f.merge(pitcher_history(pitches, labels), on=["pitcher", "game_date"], how="left")
    f = f.merge(batter_history(all_pitches), on=["batter", "game_date"], how="left")
    assert len(f) == len(core), "a merge duplicated rows"
    return f


def main() -> None:
    pitches = pd.read_parquet(PROCESSED_DIR / "pitches.parquet")
    all_pitches = pd.read_parquet(PROCESSED_DIR / "all_pitches.parquet")
    raw = load_raw()
    raw = raw[raw["game_type"].isin([REGULAR, *POSTSEASON])].drop_duplicates(KEY)

    f = build(pitches, all_pitches, raw)
    f.to_parquet(PROCESSED_DIR / "features.parquet", index=False)

    groups = feature_groups(f.columns)
    print(f"features.parquet: {len(f):,} pitches, "
          f"{sum(len(g) for g in groups.values())} feature columns")
    for name, cols in groups.items():
        print(f"  {name:14s} {len(cols):3d}  {cols[:6]}{' ...' if len(cols) > 6 else ''}")
    print("\nrows per split:", f["split"].value_counts().to_dict())
    print("missing history (first day of data):", int(f["usage_FF"].isna().sum()))


if __name__ == "__main__":
    main()
