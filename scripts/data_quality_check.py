"""Perform data quality checks on the raw user behavior dataset."""

from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "user_behavior.csv"

CHUNK_SIZE = 200000


def check_data_quality(file_path: Path) -> None:
    """Perform chunk-based data quality checks.

    Args:
        file_path: Path to the raw CSV dataset.
    """

    total_rows = 0

    unique_users = set()
    unique_items = set()
    unique_categories = set()

    missing_values: Counter[str] = Counter()
    behavior_counts: Counter[str] = Counter()

    invalid_values: Counter[str] = Counter()
    time_counts: Counter[str] = Counter()

    chunks = pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        dtype="string",
        skip_blank_lines=False,
    )

    for chunk_number, chunk in enumerate(chunks, start=1):
        total_rows += len(chunk)

        # Accumulate missing values across chunks.
        missing_values.update(chunk.isna().sum().to_dict())

        # Collect unique identifiers across all chunks.
        unique_users.update(chunk["user_id"].dropna().unique())
        unique_items.update(chunk["item_id"].dropna().unique())
        unique_categories.update(chunk["item_category"].dropna().unique())

        # Accumulate behavior frequencies.
        behavior_counts.update(chunk["behavior_type"].value_counts().to_dict())

        # Validate identifier formats.
        for column in ["user_id", "item_id", "item_category"]:
            values = chunk[column].dropna()

            invalid_values[column] += int((~values.str.fullmatch(r"[0-9]+")).sum())

        # Validate behavior codes.
        valid_behaviors = ["1", "2", "3", "4"]

        invalid_values["behavior_type"] += int(
            (~chunk["behavior_type"].dropna().isin(valid_behaviors)).sum()
        )

        # Collect timestamp frequencies.
        time_counts.update(chunk["time"].value_counts().to_dict())

        if chunk_number % 10 == 0:
            print(f"Processed {total_rows:,} rows...")

    # Validate timestamps after processing all chunks.
    time_series = pd.Series(list(time_counts.keys()), dtype="string")

    parsed_time = pd.to_datetime(
        time_series,
        format="%Y-%m-%d %H",
        errors="coerce",
    )

    valid_time_mask = (
        time_series.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}")
        & parsed_time.notna()
    )

    invalid_values["time"] = sum(
        time_counts[value] for value in time_series[~valid_time_mask]
    )

    valid_times = parsed_time[valid_time_mask]

    print("\n=== Dataset Overview ===")
    print(f"Total rows: {total_rows:,}")
    print(f"Unique users: {len(unique_users):,}")
    print(f"Unique items: {len(unique_items):,}")
    print(f"Unique categories: {len(unique_categories):,}")

    print("\n=== Missing Value Analysis ===")

    for column, count in missing_values.items():
        percentage = count / total_rows * 100
        print(f"{column}: {count:,} ({percentage:.4f}%)")

    print("\n=== Behavior Distribution ===")

    for behavior, count in sorted(behavior_counts.items()):
        percentage = count / total_rows * 100
        print(f"Behavior {behavior}: " f"{count:,} ({percentage:.4f}%)")

    print("\n=== Data Validity Analysis ===")

    for column, count in invalid_values.items():
        percentage = count / total_rows * 100
        print(f"{column}: {count:,} ({percentage:.4f}%)")

    print("\n=== Time Range Analysis ===")

    if not valid_times.empty:
        print(f"Start time: {valid_times.min()}")
        print(f"End time: {valid_times.max()}")
        print(f"Unique valid hours: {valid_times.nunique()}")

        date_range = (
            valid_times.max().normalize() - valid_times.min().normalize()
        ).days + 1

        print(f"Total calendar days: {date_range}")
    else:
        print("No valid timestamps found.")


def main() -> None:
    """Execute the data quality inspection."""

    check_data_quality(DATA_PATH)


if __name__ == "__main__":
    main()
