"""Inspect the raw Google Shopping user behavior dataset."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "user_behavior.csv"


def main() -> None:
    """Inspect the structure and basic properties of the raw dataset."""

    df = pd.read_csv(DATA_PATH, nrows=10000)

    print("=== Dataset Preview ===")
    print(df.head(10))

    print("\n=== Sample Shape ===")
    print(df.shape)

    print("\n=== Dataset Information ===")
    df.info()

    print("\n=== Missing Values ===")
    print(df.isnull().sum())

    print("\n=== Unique Values ===")
    print(df.nunique())

    print("\n=== Behavior Distribution ===")
    print(df["behavior_type"].value_counts())

    print("\n=== Descriptive Statistics ===")
    print(df.describe(include="all"))


if __name__ == "__main__":
    main()
