"""Load the raw UCI HAR inertial signals into a DuckDB time-series store.

UCI HAR ships 2.56 s windows (128 samples at 50 Hz, 50 % overlap) of 9 inertial
channels recorded by a waist-mounted smartphone. We store them sample by sample
so that every downstream step (validation, chunking, features) goes through SQL.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

CHANNELS = [
    f"{sig}_{axis}"
    for sig in ("body_acc", "body_gyro", "total_acc")
    for axis in ("x", "y", "z")
]
SAMPLE_RATE_HZ = 50
WINDOW_LEN = 128
ACTIVITIES = {1: "walking", 2: "walking_upstairs", 3: "walking_downstairs",
              4: "sitting", 5: "standing", 6: "laying"}


def _load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_dir = root / split / "Inertial Signals"
    x = np.stack(
        [np.loadtxt(sig_dir / f"{ch}_{split}.txt", dtype=np.float32) for ch in CHANNELS],
        axis=-1,
    )  # (windows, 128, 9)
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int32)
    labels = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int32)
    return x, subjects, labels


def ingest(har_root: str | Path, db_path: str | Path) -> dict[str, int]:
    """Create `windows` and `samples` tables from the HAR folder. Idempotent."""
    root = Path(har_root)
    con = duckdb.connect(str(db_path))
    con.execute("DROP TABLE IF EXISTS samples")
    con.execute("DROP TABLE IF EXISTS windows")
    con.execute(
        "CREATE TABLE windows (window_id INTEGER PRIMARY KEY, split VARCHAR, "
        "subject INTEGER, activity VARCHAR)"
    )
    cols = ", ".join(f"{c} REAL" for c in CHANNELS)
    con.execute(
        f"CREATE TABLE samples (window_id INTEGER, step SMALLINT, ts DOUBLE, {cols})"
    )

    offset = 0
    for split in ("train", "test"):
        x, subjects, labels = _load_split(root, split)
        n = len(x)
        ids = np.arange(offset, offset + n)
        win = pd.DataFrame({
            "window_id": ids, "split": split, "subject": subjects,
            "activity": [ACTIVITIES[int(a)] for a in labels],
        })
        steps = np.tile(np.arange(WINDOW_LEN), n)
        flat = pd.DataFrame(x.reshape(-1, len(CHANNELS)), columns=CHANNELS)
        flat.insert(0, "ts", steps / SAMPLE_RATE_HZ)
        flat.insert(0, "step", steps.astype(np.int16))
        flat.insert(0, "window_id", np.repeat(ids, WINDOW_LEN))
        con.register("win_df", win)
        con.register("flat_df", flat)
        con.execute("INSERT INTO windows SELECT * FROM win_df")
        con.execute("INSERT INTO samples SELECT * FROM flat_df")
        offset += n

    counts = {
        "windows": con.execute("SELECT count(*) FROM windows").fetchone()[0],
        "samples": con.execute("SELECT count(*) FROM samples").fetchone()[0],
    }
    con.close()
    return counts
