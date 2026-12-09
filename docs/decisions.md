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
