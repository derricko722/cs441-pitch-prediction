# Does History Tell You Everything About the Next Pitch?

CS 441 (Fall 2026) final project: predicting MLB pitch selection from public
Statcast data (Baseball Savant). The project predicts two things before each
pitch is thrown: its pitch type and its Statcast zone. The inputs are the game
state, the pitch sequence so far, pitcher tendencies, and batter tendencies.

## Results at a glance

Test set: the 2026 regular season after the All-Star break, 24,062 pitches
from 30 starting pitchers. Each model was evaluated on it once.

| | Pitcher-by-count lookup | LightGBM |
|---|---|---|
| Pitch type log loss | 1.630 | **1.476** (9.5% better) |
| Pitch type top-1 accuracy | 34.5% | **38.8%** |
| Zone log loss | 2.388 | **2.343** (1.9% better) |

- **Feature-group ablation:** game situation, the at-bat sequence, and pitcher
  and batter history each add a significant gain for pitch type. Significance
  comes from a paired bootstrap over games.
- **Zone:** location is barely predictable beyond the count.
- **Full results:** `results/` and the report.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only: LightGBM needs OpenMP
brew install libomp
```

## Pipeline

Run the steps in order from this folder. Each step reads the output of the
steps before it.

| Step | Command | Output |
|---|---|---|
| 1. Download raw data (weekly Statcast pulls, 2023-2026) | `python src/download.py` | `data/raw/` |
| 2a. Explore raw data | `notebooks/01_data_exploration.ipynb` | findings behind every cleaning rule |
| 2. Clean, select pitchers, split by date | `python src/curate.py` | `data/processed/pitches.parquet`, `results/curation_counts.csv`, `pitcher_pool.csv`, `split_counts.csv` |
| 3. Build features | `python src/features.py` | `data/processed/features.parquet` |
| 4. Train on train, predict validation (phase 1) | `python src/train.py`, then `python src/train.py --ablation` | validation predictions |
| 5. Score validation | `python src/evaluate.py` | `results/val_metrics.csv` |
| 6. Hyperparameter search on validation | `python src/tune.py` | `results/tuning.csv` |
| 7. Refit on train + validation, score test once, bootstrap significance (phase 2) | `python src/test.py` | `results/test_metrics.csv`, `significance.csv`, `phase1_trees.json` |
| 8. Figures and example predictions | `python src/figures.py` | `results/figures/`, `results/pitcher_predictability.csv`, `results/examples.csv` |
| 9. Demo data for one test-period game | `python src/demo_data.py` | `demo/data.js` |

Leakage and sanity tests check the built features: run `pytest`.

## Demo

`demo/index.html` replays a test-period game pitch by pitch from the umpire's view
(default: Logan Gilbert vs HOU, 2026-09-22). Before each pitch it shows the final
LightGBM's pitch-type odds and a heat map over the 13 zones, next to the
pitcher-by-count lookup. You call the pitch, then it is thrown along its real
Statcast path and speed and scored for you, the model and the lookup. Open the
file in a browser; it needs an internet connection to load Three.js. To replay
another game of a core pitcher, run `python src/demo_data.py --game <game_pk>`.

## Splits

Splits are by date, never random.

| Split | Period | Core-pool pitches |
|---|---|---|
| Train | 2023-2025 regular seasons | 245,310 |
| Validation | 2026 regular season through Jul 12 | 40,191 |
| Test | 2026 regular season from Jul 16 | 24,062 |
| Postseason (subset) | 2026 postseason | 690 |

## Documentation

- `docs/decisions.md`: every data and modeling decision, with its evidence.
- `docs/data_dictionary.md`: all 118 raw Statcast columns, and why each is
  kept or dropped (the data card).
- `CONTEXT.md`: glossary of the terms used in the code and report.

## Layout

```
src/        pipeline scripts (common.py holds shared paths and constants)
docs/       decision log and data dictionary
tests/      leakage and sanity tests
notebooks/  data exploration
data/       raw and processed data (not in git; rebuilt by steps 1-3)
results/    tables and figures used in the report
demo/       at-bat replay demo (index.html, data from src/demo_data.py)
```

## Data

Raw Statcast data is public but is not redistributed here. Steps 1-3 rebuild
the exact datasets. Weekly downloads from Baseball Savant can differ slightly
in raw row counts between pulls. Two independent downloads gave identical
curated splits (see D20 in `docs/decisions.md`).
