"""Check duplicate behavior keys across CSV chunks without altering the source."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "user_behavior.csv"
KEY = ["user_id", "item_id", "behavior_type", "time"]
CATEGORY = "item_category"
CHUNK_SIZE = 200_000
BUCKETS = 32


def _partition(source: Path, folder: Path, chunk_size: int) -> Counter[str]:
    """Group a user's rows together on disk while counting within-chunk repeats."""
    totals: Counter[str] = Counter()
    with pd.read_csv(
        source,
        usecols=KEY + [CATEGORY],
        dtype="string",
        chunksize=chunk_size,
        skip_blank_lines=False,
    ) as chunks:
        for number, chunk in enumerate(chunks, start=1):
            if chunk.isna().any().any():
                raise ValueError(
                    f"Missing fields in chunk {number}. Check input first."
                )
            totals["rows"] += len(chunk)
            totals["within"] += int(chunk.duplicated(KEY).sum())
            # Hash only routes rows. Equality is tested on the four original fields.
            buckets = (
                pd.util.hash_pandas_object(chunk["user_id"], index=False) % BUCKETS
            )
            for bucket, part in chunk.groupby(buckets, sort=False):
                path = folder / str(bucket)
                path.mkdir(exist_ok=True)
                part.to_parquet(path / f"{number}.parquet", index=False)
            if number % 10 == 0:
                print(f"Processed {totals['rows']:,} rows...", flush=True)
    if not totals["rows"]:
        raise ValueError("The CSV has no data rows.")
    return totals


def _check_bucket(path: Path) -> Counter[str]:
    """Count excess records and repeated keys separately within one partition."""
    frame = pd.read_parquet(path)
    repeated = frame.loc[frame.duplicated(KEY, keep=False)]
    groups = repeated.groupby(KEY, sort=False)[CATEGORY].nunique()
    representatives = repeated.drop_duplicates(KEY, keep="first")
    return Counter(
        checked=len(frame),
        groups=len(groups),
        extra=len(repeated) - len(groups),
        conflicts=int((groups > 1).sum()),
        purchase_extra=int(
            (repeated["behavior_type"] == "4").sum()
            - (representatives["behavior_type"] == "4").sum()
        ),
    )


def check_duplicates(source: Path, chunk_size: int = CHUNK_SIZE) -> Counter[str]:
    """Count repeated four-field keys globally with two parallel readers.

    Args:
        source: Path to the original behavior CSV with a header.
        chunk_size: Rows per batch for the local comparison.

    Returns:
        Row counts, duplicate groups, excess rows and category conflicts.

    Raises:
        ValueError: The input is empty or has missing fields.
        RuntimeError: Partition totals fail to reconcile.
    """
    with TemporaryDirectory(prefix="shopping_audit_") as tmp:
        folder = Path(tmp)
        totals = _partition(source, folder, chunk_size)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for counts in pool.map(_check_bucket, folder.iterdir()):
                totals.update(counts)
    if totals["rows"] != totals["checked"] or totals["extra"] < totals["within"]:
        raise RuntimeError("Partition totals failed to reconcile.")
    totals["unique"] = totals["rows"] - totals["extra"]
    totals["missed"] = totals["extra"] - totals["within"]
    return totals


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DATA_PATH)
    result = check_duplicates(parser.parse_args().source)
    print("\n=== Global Duplicate Check ===")
    print(f"Total rows: {result['rows']:,}")
    print(f"Unique four-field keys: {result['unique']:,}")
    print(f"Repeated key groups: {result['groups']:,}")
    print(f"Excess rows: {result['extra']:,}")
    print(f"Excess share: {result['extra'] / result['rows']:.4%}")
    print(f"Within-chunk excess rows: {result['within']:,}")
    print(f"Missed by within-chunk checks: {result['missed']:,}")
    print(f"Keys with conflicting categories: {result['conflicts']:,}")
    print(f"Excess purchase rows: {result['purchase_extra']:,}")
    print("Read-only audit complete. No source records were changed.")


if __name__ == "__main__":
    _main()
