# Does History Tell You Everything About the Next Pitch?

CS 441 (Fall 2026) final project: predicting MLB pitch selection (pitch type and
Statcast zone) from game state, pitch sequence, pitcher tendencies, and batter
tendencies, using public Statcast data from Baseball Savant.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only: LightGBM needs OpenMP
brew install libomp
```

## Pipeline

Run the steps in order from this folder. Each step reads the previous step's output.

| Step | Script | Output |
|---|---|---|
| 1. Download raw data | `src/download.py` | `data/raw/` |
| 2a. Explore raw data | `notebooks/01_data_exploration.ipynb` | findings behind every cleaning rule |
| 2. Clean, select pitchers, split | `src/curate.py` | `data/processed/pitches.parquet` |
| 3. Build features | `src/features.py` | `data/processed/features.parquet` |
| 4. Train models | `src/train.py` | `results/` |
| 5. Evaluate | `src/evaluate.py` | `results/` tables and figures |

## Layout

```
src/        pipeline scripts
docs/       data dictionary (every raw column) and decision log
tests/      leakage and sanity tests
notebooks/  exploration and demo
data/       raw and processed data (not in git)
results/    tables and figures used in the report
```
