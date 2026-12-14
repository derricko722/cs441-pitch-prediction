"""Export one test-period game for the at-bat replay demo (demo/index.html).

For every pitch the core pitcher threw in the game, the export holds:
    - the situation before the pitch (count, outs, runners, score, batter, earlier pitches)
    - the final LightGBM's pitch-type and zone probabilities (refit on train + validation
      with the phase-1 tree counts, exactly as in test.py)
    - the pitcher-by-count lookup's probabilities, for comparison
    - what actually happened (pitch type, zone, plate location, speed, result), revealed
      only after the user makes a call

Plate location, speed and the batter's strike-zone top/bottom are post-release values.
They are used only to draw the pitch after it is revealed, never as model inputs.

Usage (from the project folder):
    python src/demo_data.py                 # default game: Logan Gilbert, 2026-09-22
    python src/demo_data.py --game 823428   # any test-period game of a core pitcher
Output: demo/data.js
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, ROOT, ZONES
from features import feature_groups
from models import PitcherCountLookup
from test import TREES_FILE, fit_predict

OUT = ROOT / "demo" / "data.js"
DEFAULT_GAME = 823089
PITCH_NAMES = {"FF": "4-Seam Fastball", "SI": "Sinker", "FC": "Cutter", "SL": "Slider", "ST": "Sweeper",
               "CU": "Curveball", "KC": "Knuckle Curve", "SV": "Slurve", "CH": "Changeup",
               "FS": "Split-Finger", "OTHER": "Other (rare pitch)"}


def raw_game(game_pk: int) -> pd.DataFrame:
    from pybaseball import statcast_single_game
    g = statcast_single_game(game_pk)
    return g.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])


def names(ids) -> dict[int, str]:
    from pybaseball import playerid_reverse_lookup
    t = playerid_reverse_lookup(sorted(set(int(i) for i in ids)), key_type="mlbam")
    return {int(r.key_mlbam): f"{r.name_first} {r.name_last}".title() for r in t.itertuples()}


def num(row, cols) -> dict:
    """The given numeric columns of one raw row, rounded; missing values are left out."""
    return {c: round(float(row[c]), 3) for c in cols if c in row and pd.notna(row[c])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one test game for the demo.")
    parser.add_argument("--game", type=int, default=DEFAULT_GAME)
    args = parser.parse_args()

    f = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    game = f[(f["game_pk"] == args.game) & (f["split"] == "test")]
    if game.empty:
        raise SystemExit(f"game {args.game} has no core-pitcher test pitches")
    pitcher = int(game["pitcher"].mode()[0])
    game = game[game["pitcher"] == pitcher].sort_values(["at_bat_number", "pitch_number"]).reset_index(drop=True)

    pre = f[f["split"].isin(["train", "val"])]
    cols = [c for g in feature_groups(f.columns).values() for c in g]
    trees = json.loads(TREES_FILE.read_text())
    type_p, type_classes = fit_predict("lgbm", "type", pre, game, cols, n_trees=trees["type_step_d"])
    zone_p, _ = fit_predict("lgbm", "zone", pre, game, cols, n_trees=trees["zone_step_d"])

    lookup_type = PitcherCountLookup(type_classes).fit(pre, pre["label_type"]).predict_proba(game)
    lookup_zone = PitcherCountLookup(ZONES).fit(pre, pre["zone"]).predict_proba(game)
    arsenal = sorted(set(pre.loc[pre["pitcher"] == pitcher, "label_type"]),
                     key=lambda t: -float((pre.loc[pre["pitcher"] == pitcher, "label_type"] == t).mean()))

    raw = raw_game(args.game).sort_values(["at_bat_number", "pitch_number"])
    raw = raw.set_index(["at_bat_number", "pitch_number"])
    who = names(set(raw["batter"]) | {pitcher})
    first = raw[raw["pitcher"] == pitcher].iloc[0]  # Statcast returns the game newest-first
    pitching_home = first["inning_topbot"] == "Top"  # the home team pitches in the top half
    team = {"pitcher": first["home_team"] if pitching_home else first["away_team"],
            "batting": first["away_team"] if pitching_home else first["home_team"]}

    pitches = []
    for i, r in game.iterrows():
        key = (int(r["at_bat_number"]), int(r["pitch_number"]))
        g = raw.loc[key]
        earlier = raw.loc[(raw.index.get_level_values(0) == key[0]) & (raw.index.get_level_values(1) < key[1])]
        pitches.append({
            "ab": key[0], "n": key[1], "inning": int(r["inning"]), "half": g["inning_topbot"],
            "outs": int(r["outs"]), "balls": int(r["count"][0]), "strikes": int(r["count"][2]),
            "bases": [int(r["on_1b"]), int(r["on_2b"]), int(r["on_3b"])],
            "pitcherScore": int(g["fld_score"]), "battingScore": int(g["bat_score"]),
            "batter": who.get(int(r["batter"]), str(int(r["batter"]))), "stand": r["stand"],
            "gamePitch": int(r["game_pitch_count"]) + 1, "tto": int(r["times_through_order"]),
            "earlier": [{"type": e["pitch_type"] if isinstance(e["pitch_type"], str) else "—",
                         "zone": None if pd.isna(e["zone"]) else int(e["zone"]),
                         "mph": None if pd.isna(e["release_speed"]) else round(float(e["release_speed"]), 1),
                         "result": e["description"]} for _, e in earlier.iterrows()],
            "model": {"type": [round(float(p), 4) for p in type_p[i]], "zone": [round(float(p), 4) for p in zone_p[i]]},
            "lookup": {"type": [round(float(p), 4) for p in lookup_type[i]],
                       "zone": [round(float(p), 4) for p in lookup_zone[i]]},
            "actual": {"type": r["label_type"], "raw": g["pitch_type"], "zone": int(r["zone"]),
                       "x": round(float(g["plate_x"]), 3), "z": round(float(g["plate_z"]), 3),
                       "szTop": round(float(g["sz_top"]), 3), "szBot": round(float(g["sz_bot"]), 3),
                       "mph": round(float(g["release_speed"]), 1), "result": g["description"],
                       "event": g["events"] if isinstance(g["events"], str) else None,
                       "des": g["des"] if isinstance(g["events"], str) and isinstance(g["des"], str) else None,
                       # Statcast 9-parameter fit (feet, seconds, at y = 50 ft) and release point:
                       # the demo replays the real trajectory, speed and break of this pitch.
                       "phys": num(g, ["vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x",
                                       "release_pos_y", "release_pos_z", "release_spin_rate"]),
                       "bb": num(g, ["launch_speed", "launch_angle", "hit_distance_sc", "hc_x", "hc_y"])},
        })

    data = {
        "game": {"pk": args.game, "date": str(game["game_date"].iloc[0].date()),
                 "pitcher": who.get(pitcher, game["player_name"].iloc[0]), "throws": game["p_throws"].iloc[0],
                 "pitcherTeam": team["pitcher"], "battingTeam": team["batting"]},
        "typeClasses": type_classes, "zoneClasses": ZONES, "arsenal": arsenal,
        "pitchNames": PITCH_NAMES, "pitches": pitches,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("// Generated by src/demo_data.py; do not edit.\nwindow.DEMO_DATA = "
                   + json.dumps(data, ensure_ascii=False) + ";\n")
    top1 = np.mean([np.argmax(p["model"]["type"]) == type_classes.index(p["actual"]["type"]) for p in pitches])
    print(f"{data['game']['pitcher']} vs {team['batting']}, {data['game']['date']}: {len(pitches)} pitches, "
          f"model top-1 pitch type {top1:.0%} -> {OUT}")


if __name__ == "__main__":
    main()
