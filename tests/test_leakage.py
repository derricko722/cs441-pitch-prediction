"""Leakage tests: no feature may depend on the pitch itself or on anything after it.

Run from the project folder after curate.py and features.py:
    pytest tests/
"""

import pandas as pd
import pytest

from common import PROCESSED_DIR
from features import batter_history, feature_groups, pitcher_history

CUTOFF = pd.Timestamp("2024-06-30")
POST_PITCH = {"release_speed", "plate_x", "plate_z", "description", "events", "type",
              "label_type", "zone", "pitch_type", "pitch_name"}

needs_data = pytest.mark.skipif(not (PROCESSED_DIR / "features.parquet").exists(),
                                reason="run curate.py and features.py first")


@pytest.fixture(scope="module")
def data():
    pitches = pd.read_parquet(PROCESSED_DIR / "pitches.parquet")
    all_pitches = pd.read_parquet(PROCESSED_DIR / "all_pitches.parquet")
    features = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    return pitches, all_pitches, features


def _same_before_cutoff(full: pd.DataFrame, cut: pd.DataFrame, keys: list[str]) -> None:
    full = full[full["game_date"] <= CUTOFF].set_index(keys).sort_index()
    cut = cut.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(full, cut.loc[full.index], check_dtype=False)


@needs_data
def test_pitcher_history_ignores_the_future(data):
    pitches, _, _ = data
    labels = pitches["label_type"].unique().tolist()
    full = pitcher_history(pitches, labels)
    cut = pitcher_history(pitches[pitches["game_date"] <= CUTOFF], labels)
    _same_before_cutoff(full, cut, ["pitcher", "game_date"])


@needs_data
def test_batter_history_ignores_the_future(data):
    _, all_pitches, _ = data
    full = batter_history(all_pitches)
    cut = batter_history(all_pitches[all_pitches["game_date"] <= CUTOFF])
    _same_before_cutoff(full, cut, ["batter", "game_date"])


@needs_data
def test_history_ignores_the_same_day(data):
    """D24: a pitch's history must not change if its own game day is removed."""
    _, all_pitches, _ = data
    day = pd.Timestamp("2025-06-02")
    full = batter_history(all_pitches).set_index(["batter", "game_date"])
    upto = batter_history(all_pitches[all_pitches["game_date"] <= day]).set_index(["batter", "game_date"])
    rows = full.xs(day, level="game_date")
    pd.testing.assert_frame_equal(rows, upto.xs(day, level="game_date").loc[rows.index])


@needs_data
def test_no_post_pitch_columns_are_features(data):
    _, _, features = data
    cols = {c for g in feature_groups(features.columns).values() for c in g}
    assert not cols & POST_PITCH


@needs_data
def test_first_pitch_has_no_previous_pitch(data):
    _, _, features = data
    first = features[features["pitch_number"] == 1]
    assert (first[["prev1_type", "prev1_zone", "prev1_result"]] == "none").all().all()


@needs_data
def test_game_pitch_count_counts_earlier_pitches(data):
    """The count starts at 0 and only grows within a pitcher's game. It can start above 0
    when his first pitch was dropped as a label (e.g. untracked), so check 99% of games."""
    _, _, features = data
    f = features.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    by_game = f.groupby(["game_pk", "pitcher"])["game_pitch_count"]
    assert (by_game.min() == 0).mean() > 0.99
    assert (by_game.diff().dropna() >= 1).all()


@needs_data
def test_previous_pitch_matches_the_data(data):
    """prev1 of each pitch equals the label of the pitch before it when both are core pitches."""
    _, _, features = data
    f = features.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    prev = f.groupby(["game_pk", "at_bat_number"])[["label_type", "pitch_number"]].shift(1)
    consecutive = (f["pitch_number"] - prev["pitch_number"]) == 1
    assert consecutive.sum() > 100_000
    assert (f.loc[consecutive, "prev1_type"] == prev.loc[consecutive, "label_type"]).all()
