# Decision log

Every choice that shapes the data or the models, with the evidence behind it.
Newest decisions are added at the bottom. "Evidence" points to the notebook
section or file that supports the decision.

Notebook: `notebooks/01_data_exploration.ipynb` (abbreviated **EDA §n**).

## Data collection

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D01 | Use Statcast pitch-level data from Baseball Savant (via `pybaseball`), 2023-2026. 2023 is the first season with the pitch clock and the current rules; four seasons give three for training and one for evaluation. | Proposal | Dec 8 |
| D02 | Download every pitch, week by week, from Opening Day to the end of the World Series, without filtering. Raw files stay an untouched copy of the source; all filtering happens in `curate.py`. | `src/download.py` | Dec 8 |
| D03 | Raw download: 2,962,580 pitches in 132 weekly files, no request failures. Regular seasons have 712k-721k pitches each, consistent with complete seasons. | EDA §1 | Dec 8 |

## Column selection

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D04 | Keep 26 of 118 columns: keys, players, pre-pitch game state, the two targets, and `description` / `events` for history features. | `docs/data_dictionary.md` | Dec 8 |
| D05 | Never use a column measured during or after the pitch (velocity, location, movement, swing, batted ball, run value, post-pitch scores) or describing the future (days until next game) as a feature for the current pitch. | `docs/data_dictionary.md` §5-7 | Dec 8 |
| D06 | `description` and `events` are used only to describe earlier pitches and games (previous pitch result, batter rates), never the current pitch. | `docs/data_dictionary.md` §6 | Dec 8 |

## Cleaning

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D07 | Drop spring training / exhibition games (`game_type = S`, 50,135 pitches in the 2024-2025 opening weeks). | EDA §1 | Dec 8 |
| D08 | No deduplication needed (0 duplicate pitch keys); keep the check as a safeguard. | EDA §2 | Dec 8 |
| D09 | Drop pitch-clock automatic balls and strikes (10,197 outside spring training). No pitch was chosen, and they never have a pitch type. | EDA §4 | Dec 8 |
| D10 | Drop real pitches with no pitch type or zone (1,100 outside spring training, 0.04%). Type and zone are always missing together, so one filter covers both targets. | EDA §4, §5 | Dec 8 |
| D11 | Drop pitchouts (`PO`, 197). They are a deliberate non-competitive pitch. Intentional balls do not occur (intentional walks are automatic). | EDA §4 | Dec 8 |
| D12 | Keep the rare codes `FA` ("Other") and `UN` ("Unknown"); they merge into `OTHER` through D16 or fall outside the pitcher pool. | EDA §4 | Dec 8 |
| D13 | No game-state repairs: counts, outs and innings are in range, and no at-bat has gaps in pitch numbering. Cap times through the order at 4 (a 5th time occurs on 4 pitches). | EDA §7 | Dec 8 |

## Splits

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D14 | Split by date, never randomly: train = 2023-2025 regular seasons; validation = 2026 regular season through Jul 12; test = 2026 regular season from Jul 16; postseason subset = 2026 postseason (Sep 29 - Oct 28). The 2023-2025 postseasons are not used. | EDA §8 (no games Jul 13-15) | Dec 8 |

## Pitchers and labels

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D15 | Core pitcher pool: >= 2,000 regular-season pitches and >= 4 pitch types (each >= 3%) in every season 2023-2025, and still starting in 2026 before the All-Star break (>= 250 pitches, >= 60 per appearance). The 250 minimum (3-4 starts) keeps starters who missed time (Kikuchi, Kremer, Sears, Pivetta); 600 would have dropped them. Result: 30 pitchers, 245k train / 40.2k val / 24.1k test pitches. The proposal's 2,500 threshold leaves 12. | EDA §9, §12 | Dec 8 |
| D16 | Per pitcher, pitch types thrown < 3% of the time on pre-test data (train + val) become `OTHER`: 1.24% of core-pool pitches. | EDA §10 | Dec 8 |
| D17 | Postseason subset uses a broad pool: every pitcher with >= 1,000 pre-test pitches. Only 7 core pitchers appear in the 2026 postseason (690 pitches), versus 114 broad-pool pitchers (10,450 of 11,513 pitches). | EDA §11 | Dec 8 |
| D18 | Choices (thresholds, pitcher pools, arsenals) use only pre-test data: 2023-2025 + 2026 through Jul 12. Test-period numbers are shown only as checks (e.g. test set size) and never change a decision. | EDA §9-12 intro | Dec 8 |
| D19 | Arsenal-change subset: core pitchers who added a pitch (>= 3% in 2026 pre-break, < 3% in 2025) or shifted any pitch's usage by >= 10 points, measured on 2026 pre-break vs 2025. 17 of 30 qualify. | EDA §10 | Dec 8 |

## Verification

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D20 | Cross-check: a second, independent download (one `statcast()` call per season instead of weekly) run through `curate.py` gives identical results: 245,310 train / 40,191 val / 24,062 test / 690 post core pitches, and identical per-season, per-game-type counts. That season-at-a-time pull also returned ~36k exact duplicate `hit_into_play` rows per season, which the weekly pull (D02) does not; keep the D08 duplicate check. | Cross-check run, Dec 8 | Dec 8 |
| D21 | Note on D09: 2,084 regular-season automatic balls are intentional walks (one `automatic_ball` row with `events = intent_walk`), not pitch-clock violations. Neither involves a pitch decision, so the D09 rule is unchanged. | Analysis of 2023-2026 regular season, Dec 8 | Dec 8 |

## Modeling scope

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D22 | Train and evaluate on the core pool only for now. The broad pool is deferred; until it is trained, the postseason subset (D17) covers only the 7 core pitchers (690 pitches). | Core train 245k rows, 30 starters; broad train 1.96M rows, 696 pitchers, ~60% relievers (30% of pitches in inning 7+) | Dec 8 |
| D23 | Model set, each trained separately for pitch type and zone. Tier 1 (required): pitcher-by-count lookup, Naive Bayes, multinomial logistic regression, decision tree, random forest, LightGBM, all reported with ECE before and after post-hoc calibration. Tier 2: MLP, after tier 1 is done. Tier 3: GRU over the pitch sequence (the proposal's optional model), after tier 2. Tiers 2-3 start only once tier 1 is complete. Not used: KNN (no natural distance for mostly categorical features, slow prediction over 245k rows, zero-vote classes give infinite log loss), SVM (no native probabilities, kernel cost) and (S)ARIMA (forecasts one continuous, evenly spaced series, while the targets are categorical per pitch; using it for per-start usage-rate trends was considered and dropped). The feature-group ablation (count, + at-bat sequence, + history) is run with LightGBM only. | Course lectures L02, L07, L08, L12, L13, L15, L18, L23 | Dec 8 |

## Features

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D24 | History features use only games on earlier dates (strictly before `game_date`), so the first game of a doubleheader never feeds the second. Within-game features (pitch count this game, earlier pitches in the at-bat, times through the order) use earlier pitches of the same game. | Proposal 3c ("before the game") | Dec 8 |
| D25 | History is cumulative from the first day of data (2023-03-30). Every history rate is shrunk toward the league rate, `(successes + m * league_rate) / (trials + m)`, with `m` tuned on validation. Small samples occur early in 2023 and throughout for per-pitch-type batter rates (e.g. a regular batter has only ~200 swings against changeups after two seasons). | Analysis, Dec 8 | Dec 8 |
| D26 | History features keep updating through validation and test: a test pitch on Aug 10 uses games through Aug 9, while model weights stay fixed. This mirrors real use (new results arrive daily, the model is not retrained) and computes features identically in every split. | — | Dec 8 |
| D27 | Keep every real pitch, including pitches in at-bats with a pitch-clock violation (~3,000 at-bats, ~11.5k pitches, 0.40%) and in truncated at-bats (`truncated_pa`: 1,236 at-bats, 3,181 pitches). Whether an at-bat finishes is unknown when a pitch is chosen, so filtering on it would select on the future. Automatic balls and strikes are never labels (D09) but are kept as the previous event for the next pitch's sequence features (categories `automatic_ball`, `automatic_strike`), so the previous-pitch features agree with the count. | Analysis of 2023-2026 regular season, Dec 8 | Dec 8 |

## Training and evaluation

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D28 | Two-phase protocol for every model, including the lookup baseline. Phase 1: train on train, choose features and hyperparameters on validation (validation may be reused). A setup passes phase 1 if its validation log loss beats the pitcher-by-count lookup. Phase 2: refit with the phase-1 settings on train + validation; LightGBM uses the phase-1 best iteration count instead of early stopping. Test is evaluated once. Report both validation and test results. | Proposal 4b | Dec 8 |

## Feature set

| ID | Decision | Evidence | Date |
|---|---|---|---|
| D29 | Outputs: a probability vector over pitch-type labels (core pool: FF, SI, SL, CH, CU, ST, FC, KC, FS, SV, OTHER; types outside the pitcher's arsenal get a small floor, then renormalize) and one over the 13 zones; one model per target. Inputs in five groups. **A. Game situation:** count, outs, runners on 1B/2B/3B (0/1), inning, score difference from the pitcher's side (`fld_score - bat_score`), `p_throws`, `stand`. **B. At-bat sequence:** pitch number in the at-bat; label type, zone and `description` of the previous pitches (D27 events included). **C. In-game:** the pitcher's pitch count so far this game, times through the order (capped at 4). **D. Pitcher history:** pitcher ID, usage rate of each pitch type. **E. Batter history** (computed over all pitchers, `all_pitches.parquet`): strikeout rate, chase rate (swings at zones 11-14 / pitches in zones 11-14), whiff rate against each pitch type (whiffs / swings). D and E follow D24-D26. | Proposal 3c, 3d | Dec 9 |
| D30 | Sequence features look back exactly 3 pitches; slots before the first pitch of the at-bat are `none`. At-bats average 3.9 pitches, so 3 slots cover most of each at-bat. | Analysis, Dec 8 | Dec 9 |
| D31 | Feature-group ablation with LightGBM in four cumulative steps: (1) count + pitcher ID, roughly the information of the pitcher-by-count lookup; (2) + rest of game situation and in-game (A, C); (3) + at-bat sequence (B); (4) + pitcher and batter history (D, E). | Proposal 4c | Dec 9 |
| D32 | The pitcher's per-count usage rate (the lookup's output) is not a main feature, because gains would then mostly come from the lookup itself. It is tried once as an extra ablation step. | — | Dec 9 |
