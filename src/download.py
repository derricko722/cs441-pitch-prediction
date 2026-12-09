"""Step 1: download raw Statcast pitch data (2023-2026) from Baseball Savant.

Every pitch is pulled one week at a time with pybaseball and saved as
data/raw/statcast_<start>_<end>.parquet. Weeks that are already on disk are
skipped, so the script can be stopped and rerun safely.

Nothing is filtered here: spring training, regular season and postseason are
all kept exactly as Baseball Savant returns them. Cleaning happens in
curate.py, so the raw files stay an untouched copy of the source.

Usage (from the project folder):
    python src/download.py                  # all four seasons
    python src/download.py --seasons 2026   # one season
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Opening Day through the last World Series game of each season.
SEASON_WINDOWS = {
    2023: (date(2023, 3, 30), date(2023, 11, 5)),
    2024: (date(2024, 3, 20), date(2024, 11, 2)),
    2025: (date(2025, 3, 18), date(2025, 11, 5)),
    2026: (date(2026, 3, 25), date(2026, 11, 7)),
}

PAUSE_SECONDS = 2  # wait between requests to be polite to Baseball Savant


def week_chunks(start: date, end: date):
    """Split [start, end] into consecutive 7-day windows (the last may be shorter)."""
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=6), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def fetch(start: date, end: date, retries: int = 3) -> pd.DataFrame:
    """Download one window of pitches, retrying on network errors."""
    from pybaseball import statcast  # slow to import, so only load it when needed

    for attempt in range(1, retries + 1):
        try:
            df = statcast(start.isoformat(), end.isoformat(), verbose=False, parallel=True)
            return df if df is not None else pd.DataFrame()
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {start}..{end}: {exc}", flush=True)
            time.sleep(10 * attempt)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw Statcast data.")
    parser.add_argument("--seasons", type=int, nargs="+", default=sorted(SEASON_WINDOWS),
                        choices=sorted(SEASON_WINDOWS))
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for season in args.seasons:
        for start, end in week_chunks(*SEASON_WINDOWS[season]):
            out = RAW_DIR / f"statcast_{start}_{end}.parquet"
            if out.exists():
                continue
            df = fetch(start, end)
            # Write to a temp file, then rename: a crash never leaves a half-written file.
            tmp = out.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.rename(out)
            total += len(df)
            print(f"{start}..{end}: {len(df):>7,} pitches", flush=True)
            time.sleep(PAUSE_SECONDS)
    print(f"done: {total:,} new pitches downloaded")


if __name__ == "__main__":
    main()
