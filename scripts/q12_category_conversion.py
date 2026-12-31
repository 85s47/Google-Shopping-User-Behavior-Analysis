"""Q12: purchase in the same category 1 to 168 hours after first view."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q12_category_conversion.sql"
BASE = ROOT / "data/interim/base_tables/category_base.parquet"
OUTPUT = ROOT / "results/tables/q12_category_conversion.csv"
MIN_ELIGIBLE = 500


def category_conversion(database: Path = DATABASE) -> pd.DataFrame:
    """Use elapsed clock hours and reject gaps in the observed hourly calendar."""
    times = query("SELECT event_hour FROM dim_time ORDER BY event_hour", path=database)
    hours = pd.to_datetime(times.event_hour)
    if hours.empty or not hours.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Missing hours in dim_time")
    data = query(SQL.read_text(encoding="utf-8"), path=database)
    if data.empty or not data.item_category.is_unique or data.isna().any().any():
        raise ValueError("Missing or duplicate category results")
    matched = data.strict + data.tie_only
    if not (
        data.viewers.between(0, data.distinct_users)
        & data.viewers.le(data.raw_views)
        & data.buyers.between(0, data.distinct_users)
        & data.buyers.le(data.raw_purchases)
        & data.eligible.between(0, data.viewers)
        & matched.le(data.eligible)
        & matched.le(data.buyers)
        & data.strict.ge(0)
        & data.tie_only.ge(0)
    ).all():
        raise ValueError("Inconsistent category counts")
    data["excluded"] = data.viewers - data.eligible
    data["unmatched"] = data.eligible - matched
    denom = data.eligible.where(data.eligible.gt(0))
    data["strict_pct"] = 100 * data.strict / denom
    data["incl_ties_pct"] = 100 * matched / denom
    return data


def check_base(data: pd.DataFrame, base: Path) -> None:
    """Match all categories, including those with no eligible views."""
    fields = [
        "item_category",
        "distinct_users",
        "distinct_buyers",
        "raw_views",
        "raw_purchases",
    ]
    ref = pd.read_parquet(base, columns=fields).rename(
        columns={"distinct_buyers": "buyers"}
    )
    if not ref.item_category.is_unique or set(ref.item_category) != set(
        data.item_category
    ):
        raise ValueError("Category IDs differ from category_base")
    ref = ref.set_index("item_category")
    for field in ref.columns:
        expected = data.item_category.map(ref[field])
        if expected.isna().any() or not data[field].eq(expected).all():
            raise ValueError(f"category_base mismatch for {field}")


def ranking(data: pd.DataFrame, minimum: int = MIN_ELIGIBLE) -> pd.DataFrame:
    """Sort using unrounded percentages. Filter only the displayed rows."""
    if minimum < 1:
        raise ValueError("Minimum must be positive")
    return data.loc[data.eligible.ge(minimum)].sort_values(
        ["strict_pct", "eligible", "item_category"], ascending=[False, False, True]
    )


def run(database: Path = DATABASE, base: Path = BASE, output: Path = OUTPUT) -> None:
    """Export the complete category table and print a size-filtered preview."""
    print("Checking hourly coverage and computing first-view windows...", flush=True)
    data = category_conversion(database)
    check_base(data, base)
    board = ranking(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        data.round(4).to_csv(staged, index=False)
        staged.replace(output)
    print(f"Viewed user-category pairs: {data.viewers.sum():,}")
    n = int(data.eligible.sum())
    print(f"Eligible: {n:,} | Excluded: {data.excluded.sum():,}")
    print(f"Strict: {data.strict.sum():,} | Tie only: {data.tie_only.sum():,}")
    if n:
        print(f"Strict conversion: {100 * data.strict.sum() / n:.4f}%")
        relaxed = 100 * (data.strict.sum() + data.tie_only.sum()) / n
        print(f"Including same-hour matches: {relaxed:.4f}%")
    else:
        print("No eligible views. Conversion undefined.")
    print(
        f"\nCategories with >= {MIN_ELIGIBLE} eligible viewers: {len(board):,} | Top 10"
    )
    cols = ["item_category", "viewers", "eligible", "strict", "tie_only", "strict_pct"]
    print(board[cols].head(10).round(4).to_string(index=False))
    print(f"PASS | {len(data):,} categories reconciled with category_base | {output}")


if __name__ == "__main__":
    run()
