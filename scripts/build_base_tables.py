"""Build four full-window base tables from Step 8 with bounded batch reads.

Run from the project root with python scripts/build_base_tables.py.
unique_* counts consolidated hourly keys; raw_* sums original record counts.
These are descriptive tables. Restrict inputs to history before model training.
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

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = {
    "user_id": "user_base",
    "item_id": "item_base",
    "item_category": "category_base",
    "time": "time_base",
}
BEHAVIORS = {1: "views", 2: "favorites", 3: "carts", 4: "purchases"}
FLAGS = [
    "raw_events_iqr",
    "raw_events_sigma3",
    "unique_events_iqr",
    "unique_events_sigma3",
]
BUCKETS = 24
BATCH_SIZE = 200_000


def _bucket_ids(keys: pd.Series) -> pd.Series:
    # Hashing only selects a disk partition. Actual grouping always uses the key.
    return pd.util.hash_pandas_object(keys, index=False) % BUCKETS


def _source_totals(source: Path) -> Counter[str]:
    """Compute independent controls from the two measure columns."""
    totals: Counter[str] = Counter()
    with pq.ParquetFile(source) as reader:
        for batch in reader.iter_batches(
            batch_size=BATCH_SIZE, columns=["behavior_type", "behavior_count"]
        ):
            data = batch.to_pandas()
            codes = data["behavior_type"]
            weights = data["behavior_count"].astype("int64")
            if not codes.isin(BEHAVIORS).all() or (weights < 1).any():
                raise ValueError("Invalid behavior code or count in Step 8 output.")
            totals["unique_events"] += len(data)
            totals["raw_events"] += int(weights.sum())
            for code, name in BEHAVIORS.items():
                mask = codes.eq(code)
                totals[f"unique_{name}"] += int(mask.sum())
                totals[f"raw_{name}"] += int(weights[mask].sum())
    if not totals["unique_events"]:
        raise ValueError("Step 8 output is empty.")
    return totals


def _partition(source: Path, folder: Path, key: str) -> list[Path]:
    """Bring a key's records together before distinct-count calculations."""
    with pq.ParquetFile(source) as reader:
        for number, batch in enumerate(reader.iter_batches(batch_size=BATCH_SIZE)):
            frame = batch.to_pandas(types_mapper=pd.ArrowDtype)
            if frame.isna().any().any():
                raise ValueError("Missing fields in the cleaned input.")
            for bucket, part in frame.groupby(_bucket_ids(frame[key]), sort=False):
                dest = folder / str(bucket)
                dest.mkdir(exist_ok=True)
                part.to_parquet(dest / f"{number}.parquet", index=False)
    return sorted(folder.iterdir())


def _aggregate(path: Path, key: str) -> pd.DataFrame:
    """Aggregate a whole partition, never summing distinct counts across chunks."""
    data = pd.read_parquet(path, dtype_backend="pyarrow")
    data["behavior_count"] = data["behavior_count"].astype("int64")
    data["day"] = data["time"].dt.floor("D")
    fields = {
        "unique_events": ("behavior_count", "size"),
        "raw_events": ("behavior_count", "sum"),
    }
    for code, label in BEHAVIORS.items():
        mask = data["behavior_type"].eq(code).astype("int64")
        data[f"unique_{label}"] = mask
        data[f"raw_{label}"] = mask * data["behavior_count"]
        for prefix in ("unique", "raw"):
            field = f"{prefix}_{label}"
            fields[field] = (field, "sum")
    if key != "time":
        fields.update(
            first_hour=("time", "min"),
            last_hour=("time", "max"),
            active_days=("day", "nunique"),
        )
    if key != "user_id":
        fields["distinct_users"] = ("user_id", "nunique")
        data["buyer"] = data["user_id"].where(data["behavior_type"].eq(4))
        fields["distinct_buyers"] = ("buyer", "nunique")
    if key != "item_id":
        fields["distinct_items"] = ("item_id", "nunique")
    else:
        fields["item_category"] = ("item_category", "first")
    if key != "item_category":
        fields["distinct_categories"] = ("item_category", "nunique")
    table = data.groupby(key, sort=True).agg(**fields).reset_index()
    if key == "item_id" and not table["distinct_categories"].eq(1).all():
        raise ValueError(
            "Multiple categories for an item. Review before assigning one."
        )
    if key == "time":
        table["date"] = table["time"].dt.date
        table["hour"] = table["time"].dt.hour.astype("uint8")
    return table


def _join_flags(table: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Require one matching Step 7.4 record and both event counts for every user."""
    keys = ["user_id", "unique_events", "raw_events"]
    joined = table.merge(reference[keys + FLAGS], on=keys, how="left", validate="1:1")
    if joined[FLAGS].isna().any().any():
        raise ValueError("User counts or flags disagree with Step 7.4.")
    return joined


def _build(
    source: Path, target: Path, key: str, reference: pd.DataFrame | None = None
) -> None:
    """Compute two partitions at a time and stream the result to one file."""
    with TemporaryDirectory(dir=target.parent) as tmp:
        parts = _partition(source, Path(tmp), key)
        with (
            ThreadPoolExecutor(max_workers=2) as pool,
            pq.ParquetWriter(target, _schema(key), compression="zstd") as writer,
        ):
            hours = []
            for pair in batched(parts, 2):
                jobs = [pool.submit(_aggregate, path, key) for path in pair]
                for job in jobs:
                    table = job.result()
                    if key == "time":
                        hours.append(table)
                        continue
                    if key == "user_id":
                        if reference is None:
                            raise ValueError("Missing user activity flags.")
                        table = _join_flags(table, reference)
                    _write_group(writer, table, key)
            if hours:
                _write_group(writer, pd.concat(hours).sort_values("time"), key)


def _schema(key: str) -> pa.Schema:
    stamp = pa.timestamp("us")
    types = {key: stamp if key == "time" else pa.string()}
    for label in ("events", *BEHAVIORS.values()):
        types[f"unique_{label}"] = pa.int64()
        types[f"raw_{label}"] = pa.int64()
    if key != "time":
        types.update(first_hour=stamp, last_hour=stamp, active_days=pa.int32())
    if key != "user_id":
        types.update(distinct_users=pa.int32(), distinct_buyers=pa.int32())
    if key != "item_id":
        types["distinct_items"] = pa.int32()
    else:
        types["item_category"] = pa.string()
    if key != "item_category":
        types["distinct_categories"] = pa.int32()
    if key == "time":
        types.update(date=pa.date32(), hour=pa.uint8())
    if key == "user_id":
        types.update(dict.fromkeys(FLAGS, pa.bool_()))
    return pa.schema(list(types.items()))


def _write_group(writer: pq.ParquetWriter, frame: pd.DataFrame, key: str) -> None:
    table = pa.Table.from_pandas(frame, schema=_schema(key), preserve_index=False)
    writer.write_table(table.replace_schema_metadata(None), row_group_size=len(frame))


def _check(path: Path, key: str, expected: Counter[str]) -> int:
    """Check primary keys, non-null fields and all ten totals after writing."""
    sums: Counter[str] = Counter()
    seen = set()
    with pq.ParquetFile(path) as reader:
        if not reader.schema_arrow.equals(_schema(key)):
            raise ValueError(f"Schema mismatch in {path.name}")
        for i in range(reader.num_row_groups):
            data = reader.read_row_group(i).to_pandas(types_mapper=pd.ArrowDtype)
            if data.isna().any().any() or not data[key].is_unique:
                raise ValueError(f"Null or non-unique key in {path.name}")
            # Each non-time table contains exactly one row group for each hash bucket.
            if key != "time":
                buckets = _bucket_ids(data[key]).unique()
                if len(buckets) != 1 or int(buckets[0]) in seen:
                    raise ValueError(f"Partition mismatch in {path.name}")
                seen.add(int(buckets[0]))
            elif reader.num_row_groups != 1 or not data[key].is_monotonic_increasing:
                raise ValueError("Hour keys are not globally ordered.")
            for prefix in ("raw", "unique"):
                fields = [f"{prefix}_{name}" for name in BEHAVIORS.values()]
                if not data[fields].sum(axis=1).eq(data[f"{prefix}_events"]).all():
                    raise ValueError(f"Inconsistent {prefix} counts in {path.name}")
            for name in ("events", *BEHAVIORS.values()):
                if (data[f"raw_{name}"] < data[f"unique_{name}"]).any():
                    raise ValueError("Weighted count below unique count.")
            if key != "user_id" and (data.distinct_buyers > data.distinct_users).any():
                raise ValueError("More buyers than active users.")
            if key == "item_category":
                if (
                    (data.distinct_items < 1).any()
                    or (data.distinct_users < 1).any()
                    or (data.distinct_buyers < 0).any()
                    or (data.distinct_buyers > data.unique_purchases).any()
                    or (data.distinct_buyers.eq(0) != data.raw_purchases.eq(0)).any()
                    or (data.active_days < 1).any()
                    or (data.first_hour > data.last_hour).any()
                ):
                    raise ValueError("Invalid category summary.")
            sums.update({field: int(data[field].sum()) for field in expected})
        count = reader.metadata.num_rows
    if sums != expected:
        raise ValueError(f"Source totals mismatch in {path.name}")
    return int(count)


def check_category_items(category: Path, items: Path) -> None:
    """Reconcile additive counts per category against the item dimension."""
    fields = [
        f"{prefix}_{name}"
        for name in ("events", *BEHAVIORS.values())
        for prefix in ("raw", "unique")
    ]
    partial = []
    with pq.ParquetFile(items) as reader:
        for batch in reader.iter_batches(
            batch_size=BATCH_SIZE, columns=["item_category", *fields]
        ):
            df = batch.to_pandas()
            df["distinct_items"] = 1
            partial.append(df.groupby("item_category", sort=False).sum())
    if not partial:
        raise ValueError("Empty item table.")
    expected = pd.concat(partial).groupby(level=0).sum().sort_index()
    actual = pd.read_parquet(category).set_index("item_category").sort_index()
    if not actual[expected.columns].astype("int64").equals(expected):
        raise ValueError("Category totals or item counts disagree with item_base.")


def add_category(root: Path) -> Path:
    """Extend an existing three-table run without modifying existing outputs."""
    source = root / "data/processed/user_behavior_clean.parquet"
    folder = root / "data/interim/base_tables"
    target = folder / "category_base.parquet"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Existing output protected: {target}")
    controls = _source_totals(source)
    for key, name in DIMENSIONS.items():
        if key != "item_category":
            _check(folder / f"{name}.parquet", key, controls)
    print("Existing user, item and time tables reconciled.", flush=True)
    with TemporaryDirectory(dir=folder, prefix=".category_") as tmp:
        staged = Path(tmp) / target.name
        _build(source, staged, "item_category")
        count = _check(staged, "item_category", controls)
        check_category_items(staged, folder / "item_base.parquet")
        os.link(staged, target)
    print(f"PASS | category_base: {count:,} rows")
    print(f"Unique events: {controls['unique_events']:,}")
    print(f"Raw events: {controls['raw_events']:,}")
    return target


def build_base_tables(root: Path) -> Path:
    """Build and publish the user, item, category and observed-hour tables together.

    Args:
        root: Project directory containing the Step 7.4 and Step 8 files.

    Returns:
        New data/interim/base_tables directory with four verified Parquet files.

    Raises:
        FileExistsError: A previous run already exists.
        ValueError: Source or output validation fails.
    """
    source = root / "data/processed/user_behavior_clean.parquet"
    interim = root / "data/interim"
    target = interim / "base_tables"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Existing output protected: {target}")
    reference = pd.read_parquet(
        interim / "user_activity_flags.parquet", dtype_backend="pyarrow"
    )
    controls = _source_totals(source)
    print(f"Unique events: {controls['unique_events']:,}")
    print(f"Raw events: {controls['raw_events']:,}")
    with TemporaryDirectory(dir=interim, prefix=".stage9_") as tmp:
        folder = Path(tmp) / "tables"
        folder.mkdir()
        for key, name in DIMENSIONS.items():
            path = folder / f"{name}.parquet"
            print(f"Building {name}...", flush=True)
            _build(source, path, key, reference)
            count = _check(path, key, controls)
            if key == "user_id" and count != len(reference):
                raise ValueError("Missing users or stale Step 7.4 file.")
            mib = path.stat().st_size / 1024**2
            print(f"PASS | {name}: {count:,} rows, {mib:.2f} MiB")
        check_category_items(
            folder / "category_base.parquet", folder / "item_base.parquet"
        )
        folder.rename(target)
    print(f"All four tables reconciled: {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Step 9 base tables.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--category-only",
        action="store_true",
        help="Add just category_base to an existing three-table run.",
    )
    args = parser.parse_args()
    if args.category_only:
        add_category(args.root)
    else:
        build_base_tables(args.root)
