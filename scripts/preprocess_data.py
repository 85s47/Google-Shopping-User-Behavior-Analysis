"""Build one validated Parquet file from hourly behavior records (Python 3.12).

Keep this script beside check_duplicates.py. Run check_outliers.py --save-users
first. No user is filtered by an outlier flag. Existing outputs are protected.
"""

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
from check_duplicates import CATEGORY, CHUNK_SIZE, KEY, _partition

ROOT = Path(__file__).resolve().parents[1]
TIME_FORMAT = "%Y-%m-%d %H"
CODES = ("1", "2", "3", "4")
SCHEMA = pa.schema(
    [
        ("time", pa.timestamp("us")),
        ("user_id", pa.string()),
        ("item_id", pa.string()),
        ("item_category", pa.string()),
        ("behavior_type", pa.uint8()),
        ("behavior_count", pa.uint32()),
    ]
)


def _validate(frame: pd.DataFrame) -> None:
    """Reject unexpected input instead of silently losing events."""
    for field in ("user_id", "item_id", CATEGORY):
        if not frame[field].str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"Unexpected ID format in {field}. Review the source.")
    if not frame["behavior_type"].isin(CODES).all():
        raise ValueError("Unknown behavior code.")
    hours = frame["time"].drop_duplicates()
    if not hours.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}").all():
        raise ValueError("Expected YYYY-MM-DD HH timestamps.")
    pd.to_datetime(hours, format=TIME_FORMAT, errors="raise")


def _collapse(path: Path) -> tuple[pa.Table, Counter[int]]:
    """Aggregate one complete user partition, retaining row multiplicities."""
    frame = pd.read_parquet(path)
    _validate(frame)
    raw = Counter(
        {int(k): int(v) for k, v in frame["behavior_type"].value_counts().items()}
    )
    # Including category first lets us detect ambiguity before dropping any rows.
    events = (
        frame.groupby(KEY + [CATEGORY], sort=False, dropna=False)
        .size()
        .reset_index(name="behavior_count")
    )
    if events.duplicated(KEY).any():
        raise ValueError("Conflicting categories for a four-field key. Review first.")
    events["time"] = pd.to_datetime(events["time"], format=TIME_FORMAT, errors="raise")
    events["behavior_type"] = events["behavior_type"].astype("uint8")
    # Preserve IDs as strings, including any leading zeroes. Arrow checks overflow.
    table = pa.Table.from_pandas(events, schema=SCHEMA, preserve_index=False, safe=True)
    return table.replace_schema_metadata(None), raw


def _write(folder: Path, target: Path) -> Counter[int]:
    """Limit concurrent work to two partitions and write one row group per bucket."""
    raw: Counter[int] = Counter()
    with (
        ThreadPoolExecutor(max_workers=2) as workers,
        pq.ParquetWriter(target, SCHEMA, compression="zstd") as writer,
    ):
        for pair in batched(sorted(folder.iterdir()), 2):
            for table, counts in workers.map(_collapse, pair):
                raw.update(counts)
                writer.write_table(table, row_group_size=table.num_rows)
    return raw


def _verify(path: Path, flags: Path, raw: Counter[int]) -> Counter[int]:
    """Reconcile each user against step 7.4 and each behavior against the CSV."""
    reference = pd.read_parquet(
        flags, columns=["user_id", "raw_events", "unique_events"]
    ).set_index("user_id")
    if not reference.index.is_unique:
        raise ValueError("Step 7.4 contains repeated user IDs.")
    profiles = []
    weighted: Counter[int] = Counter()
    unique: Counter[int] = Counter()
    with pq.ParquetFile(path) as source:
        if not source.schema_arrow.equals(SCHEMA):
            raise ValueError("Unexpected output schema.")
        for index in range(source.num_row_groups):
            frame = source.read_row_group(index).to_pandas()
            if frame.isna().any().any() or (frame["behavior_count"] < 1).any():
                raise ValueError("Missing values or invalid multiplicity.")
            if frame.duplicated(KEY).any():
                raise ValueError("Duplicate key within a partition.")
            profiles.append(
                frame.groupby("user_id", sort=False)["behavior_count"].agg(
                    raw_events="sum", unique_events="size"
                )
            )
            by_code = frame.groupby("behavior_type")["behavior_count"]
            weighted.update({int(k): int(v) for k, v in by_code.sum().items()})
            unique.update({int(k): int(v) for k, v in by_code.size().items()})

    # Each user must occur in exactly one row group, preventing cross-group repeats.
    actual = pd.concat(profiles, verify_integrity=True)
    actual.index = actual.index.astype("string")
    reference.index = reference.index.astype("string")
    if (
        not actual.sort_index()
        .astype("int64")
        .equals(reference.sort_index().astype("int64"))
    ):
        raise ValueError("Per-user counts differ from step 7.4. Check the inputs.")
    if weighted != raw:
        raise ValueError("Weighted behavior counts do not match the CSV.")
    print(f"Users reconciled: {len(actual):,}")
    return unique


def preprocess(root: Path, chunk_size: int = CHUNK_SIZE) -> Path:
    """Consolidate events, validate the written file and only then publish it.

    Args:
        root: Project directory containing data/raw and data/interim.
        chunk_size: CSV records per batch.

    Returns:
        Path to the verified local Parquet file.

    Raises:
        FileExistsError: A previous result already exists.
        FileNotFoundError: The input CSV or step 7.4 user table is missing.
        ValueError: Schema or count validation fails.
    """
    source = root / "data/raw/user_behavior.csv"
    flags = root / "data/interim/user_activity_flags.parquet"
    target = root / "data/processed/user_behavior_clean.parquet"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Existing output protected: {target}")
    for path in (source, flags):
        if not path.is_file():
            raise FileNotFoundError(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".stage8_") as tmp:
        folder = Path(tmp) / "buckets"
        folder.mkdir()
        staged = Path(tmp) / "events.parquet"
        totals = _partition(source, folder, chunk_size)
        raw = _write(folder, staged)
        if raw.total() != totals["rows"]:
            raise ValueError("Partition row count mismatch.")
        unique = _verify(staged, flags, raw)
        # A same-volume hard link publishes atomically without replacing a file.
        os.link(staged, target)
    print(f"Raw rows / sum(behavior_count): {raw.total():,}")
    print(f"Unique four-field keys: {unique.total():,}")
    print(f"Rows consolidated: {raw.total() - unique.total():,}")
    for code in map(int, CODES):
        print(f"Behavior {code}: raw={raw[code]:,}, unique={unique[code]:,}")
    print(f"Parquet size: {target.stat().st_size / 1024**2:.2f} MiB")
    print(f"PASS | {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consolidate hourly events.")
    parser.add_argument("--root", type=Path, default=ROOT)
    preprocess(parser.parse_args().root)
