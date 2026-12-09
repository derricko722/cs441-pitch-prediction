# Data dictionary: raw Statcast columns

Source: Baseball Savant search CSV, downloaded through `pybaseball.statcast()`.
One row is one pitch. The raw download has **118 columns**. This file lists every
column, what it means, and whether the project uses it.

Missing-value rates are from a sample of 493k regular-season and postseason pitches
(2023 and 2026). Column meanings follow the Baseball Savant CSV documentation
(https://baseballsavant.mlb.com/csv-docs).

## How columns were selected

The task is to predict the **next pitch's type and zone before it is thrown**. A
column is kept only if it has one of these four roles:

| Role | Meaning | Example |
|---|---|---|
| **Target** | What we predict | `pitch_type`, `zone` |
| **Pre-pitch input** | Known before the pitch is thrown, so it can be a model feature directly | count, outs, runners |
| **History input** | Only known after a pitch, so it is never used for the current pitch. It is used to describe *earlier* pitches and games (previous pitch result, batter whiff rate) | `description`, `events` |
| **Key** | Needed to order pitches, join tables, or assign splits | `game_pk`, `pitch_number` |

Everything else is dropped. The most common reason is **leakage**: the column is
measured during or after the pitch (velocity, location, swing, batted ball, run
value) or describes the future (days until the next game). Using it as a feature
for the current pitch would give the model the answer.

Some dropped columns are legitimately known before the pitch but are not in the
proposal's feature set (for example the catcher ID). They are marked **candidate**
and listed again at the end.

Legend for the "Use" column: **K** = kept, **–** = dropped.

## 1. Game and pitch identifiers

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `game_pk` | Unique game ID | 0% | **K** | Key: groups pitches into games |
| `game_date` | Date of the game | 0% | **K** | Key: time-based splits; pregame features use only earlier dates |
| `game_year` | Season | 0% | **K** | Key: season splits and per-season pitcher volume |
| `game_type` | R regular, F wild card, D division, L LCS, W World Series, S spring | 0% | **K** | Key: removes spring training; marks the postseason subset |
| `at_bat_number` | Plate appearance number within the game | 0% | **K** | Key: groups pitches into at-bats and orders them |
| `pitch_number` | Pitch number within the at-bat (1, 2, ...) | 0% | **K** | Key and pre-pitch input: orders pitches; "pitch number" feature |
| `home_team`, `away_team` | Team abbreviations | 0% | – | Not in the proposal's features. Candidate (home-field effects) |
| `inning_topbot` | Top or bottom of the inning | 0% | – | Only identifies the home/away side. Not needed |
| `sv_id` | Old PITCHf/x pitch ID | 100% | – | Always empty |
| `des` | Text play-by-play of the plate appearance result | 74% | – | Free text; same information as `events` |

## 2. Players

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `pitcher` | Pitcher's MLBAM ID | 0% | **K** | Key: pitcher selection, pitcher features |
| `batter` | Batter's MLBAM ID | 0% | **K** | Key: batter features |
| `player_name` | Pitcher's name ("Last, First") | 0% | **K** | Readability of tables and examples only |
| `p_throws` | Pitcher handedness (L/R) | 0% | **K** | Pre-pitch input: handedness |
| `stand` | Batter side (L/R) | 0% | **K** | Pre-pitch input: handedness / platoon matchup |
| `fielder_2` | Catcher ID | 0% | – | Candidate: the catcher helps call pitches. Not in the proposal |
| `fielder_3` ... `fielder_9` | IDs of the other seven fielders | 0% | – | Not related to pitch selection |
| `age_pit`, `age_bat` | Pitcher and batter age | 0% | – | Constant per pitcher within a season; the pitcher ID covers it |
| `age_pit_legacy`, `age_bat_legacy` | Older age definition | 0% | – | Duplicate of the above |

## 3. Game state before the pitch

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `balls`, `strikes` | Count before the pitch | 0% | **K** | Pre-pitch input: count |
| `outs_when_up` | Outs before the pitch | 0% | **K** | Pre-pitch input: outs |
| `on_1b`, `on_2b`, `on_3b` | ID of the runner on each base; empty if the base is empty | 69% / 81% / 90% | **K** | Pre-pitch input: base state. Missing means "base empty", not missing data |
| `inning` | Inning number | 0% | **K** | Pre-pitch input: inning |
| `bat_score`, `fld_score` | Batting and fielding team's score before the pitch | 0% | **K** | Pre-pitch input: score difference (pitcher's view = `fld_score - bat_score`) |
| `home_score`, `away_score` | Same scores by home/away | 0% | – | Duplicate of `bat_score` / `fld_score` |
| `bat_score_diff`, `home_score_diff` | Precomputed score differences | 0% | – | Duplicate; we compute it ourselves |
| `n_thruorder_pitcher` | Times through the batting order for this pitcher (1-4+) | 0% | **K** | Pre-pitch input: times through the order |
| `n_priorpa_thisgame_player_at_bat` | Batter's earlier plate appearances this game | 0% | – | Nearly the same as times through the order |
| `pitcher_days_since_prev_game` | Pitcher's rest days | 3% | – | Candidate (fatigue). Not in the proposal |
| `batter_days_since_prev_game` | Batter's rest days | 1% | – | Unlikely to affect pitch selection |
| `if_fielding_alignment`, `of_fielding_alignment` | Defensive alignment (standard, shift, strategic) | 1% | – | Candidate: known before the pitch. Not in the proposal |
| `home_win_exp`, `bat_win_exp` | Win probability | 0% | – | Not in the proposal. Its timing relative to the pitch is not documented clearly enough to rule out leakage |

## 4. Pitch classification (targets)

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `pitch_type` | Pitch type code (FF, SI, SL, ST, CH, CU, ...) | 0.4% | **K** | **Target 1** |
| `pitch_name` | Readable pitch type name | 0.4% | **K** | Readability only (same information as `pitch_type`) |
| `zone` | Location zone: 1-9 strike zone, 11-14 outside | 0.4% | **K** | **Target 2**. History input: chase rate (swing at zone 11-14) |

## 5. Pitch tracking (measured during the pitch): leakage

All of these are measured from the ball's flight, so they are not known when the
pitch is chosen. They are dropped. Velocity and location of *earlier* pitches
would be legitimate history inputs (candidate extension), but they are not in the
proposal.

| Column | Meaning | Missing | Use |
|---|---|---|---|
| `release_speed` | Velocity at release (mph) | 0.4% | – |
| `effective_speed` | Velocity adjusted for extension | 0.5% | – |
| `release_pos_x`, `release_pos_y`, `release_pos_z` | Release point (ft) | 0.4% | – |
| `release_extension` | Extension toward the plate (ft) | 0.5% | – |
| `release_spin_rate` | Spin rate (rpm) | 0.8% | – |
| `spin_axis` | Spin direction (degrees) | 0.8% | – |
| `arm_angle` | Pitcher's arm angle | 0.8% | – |
| `pfx_x`, `pfx_z` | Horizontal and vertical movement (ft) | 0.4% | – |
| `api_break_z_with_gravity`, `api_break_x_arm`, `api_break_x_batter_in` | Break measurements | 0.4% | – |
| `plate_x`, `plate_z` | Location when crossing the plate (ft) | 0.4% | – |
| `vx0`, `vy0`, `vz0`, `ax`, `ay`, `az` | Velocity and acceleration components | 0.4% | – |
| `sz_top`, `sz_bot` | Batter's strike zone top and bottom for this pitch | 0.4% | – |

## 6. Pitch outcome (known after the pitch)

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `description` | Pitch result (ball, called_strike, swinging_strike, foul, hit_into_play, ...) | 0% | **K** | History input: previous pitch result; batter swing, whiff and chase rates. Never a feature for the current pitch |
| `events` | Plate appearance result on its last pitch (strikeout, single, walk, ...); empty otherwise | 74% | **K** | History input: batter strikeout rate. Empty on non-final pitches by design |
| `type` | B ball, S strike, X in play | 0% | – | Coarser version of `description` |
| `hit_location`, `bb_type`, `hc_x`, `hc_y`, `hit_distance_sc` | Batted-ball location and type | 67-83% | – | Outcome; not related to pitch selection |
| `launch_speed`, `launch_angle`, `launch_speed_angle`, `hyper_speed` | Batted-ball quality | 67-83% | – | Outcome |
| `estimated_ba_using_speedangle`, `estimated_woba_using_speedangle`, `estimated_slg_using_speedangle` | Expected stats from batted-ball quality | 75-83% | – | Outcome |
| `woba_value`, `woba_denom`, `babip_value`, `iso_value` | Plate appearance value components | 74% | – | Outcome |
| `bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt` | Bat tracking (swings only) | 67% | – | Outcome |
| `intercept_ball_minus_batter_pos_x_inches`, `..._y_inches`, `miss_distance` | Bat-ball contact geometry | 67-92% | – | Outcome |
| `delta_run_exp`, `delta_pitcher_run_exp`, `delta_home_win_exp` | Change in run / win expectancy caused by the pitch | 0% | – | Outcome |
| `post_bat_score`, `post_fld_score`, `post_home_score`, `post_away_score` | Scores after the pitch | 0% | – | Outcome |

## 7. Future information: leakage

| Column | Meaning | Missing | Use | Reason |
|---|---|---|---|---|
| `pitcher_days_until_next_game` | Days until the pitcher's next game | 1% | – | Describes the future |
| `batter_days_until_next_game` | Days until the batter's next game | 0.2% | – | Describes the future |

## 8. Deprecated or always empty

| Column | Missing | Use |
|---|---|---|
| `spin_dir`, `spin_rate_deprecated`, `break_angle_deprecated`, `break_length_deprecated` | 100% | – |
| `tfs_deprecated`, `tfs_zulu_deprecated`, `umpire` | 100% | – |

## Summary: the 26 kept columns

Defined once as `RAW_COLUMNS` in `src/common.py` and used by both the exploration
notebook and `src/curate.py`.

| Role | Columns |
|---|---|
| Key (6) | `game_pk`, `game_date`, `game_year`, `game_type`, `at_bat_number`, `pitch_number` |
| Players (5) | `pitcher`, `batter`, `player_name`, `p_throws`, `stand` |
| Pre-pitch state (10) | `balls`, `strikes`, `outs_when_up`, `on_1b`, `on_2b`, `on_3b`, `inning`, `bat_score`, `fld_score`, `n_thruorder_pitcher` |
| Targets (3) | `pitch_type`, `pitch_name`, `zone` |
| History inputs (2) | `description`, `events` |

## Candidate extensions (pre-pitch, not in the proposal)

These could be added later if time allows. Each would be a separate ablation:
catcher ID (`fielder_2`), pitcher rest days (`pitcher_days_since_prev_game`),
defensive alignment (`if_fielding_alignment`, `of_fielding_alignment`), home team,
and velocity / location of earlier pitches (`release_speed`, `plate_x`, `plate_z`
of the previous pitch).
