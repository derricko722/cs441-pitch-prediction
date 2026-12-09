"""Paths and constants shared by every pipeline step."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Time-based splits. 2026 All-Star break: last games Jul 12, play resumed Jul 16.
TRAIN_SEASONS = (2023, 2024, 2025)
EVAL_SEASON = 2026
VAL_END = "2026-07-12"
TEST_START = "2026-07-16"

REGULAR = "R"
POSTSEASON = ("F", "D", "L", "W")  # Wild Card, Division Series, LCS, World Series

# Statcast zones: 1-9 inside the strike zone, 11-14 outside it.
ZONES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]

OTHER = "OTHER"
RARE_TYPE_SHARE = 0.03  # pitch types under 3% of a pitcher's usage become OTHER

# The 26 raw columns the project uses, by role. See docs/data_dictionary.md
# for every raw column and why it is kept or dropped.
KEY_COLUMNS = ["game_pk", "game_date", "game_year", "game_type", "at_bat_number", "pitch_number"]
PLAYER_COLUMNS = ["pitcher", "batter", "player_name", "p_throws", "stand"]
STATE_COLUMNS = ["balls", "strikes", "outs_when_up", "on_1b", "on_2b", "on_3b", "inning",
                 "bat_score", "fld_score", "n_thruorder_pitcher"]
TARGET_COLUMNS = ["pitch_type", "pitch_name", "zone"]
HISTORY_COLUMNS = ["description", "events"]  # only ever used for earlier pitches
RAW_COLUMNS = KEY_COLUMNS + PLAYER_COLUMNS + STATE_COLUMNS + TARGET_COLUMNS + HISTORY_COLUMNS
