"""Q07: compare category reach and purchasing using period-wide distinct users."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q07_category_rankings.sql"
BASE = ROOT / "data/interim/base_tables/category_base.parquet"
OUTPUT = ROOT / "results/tables/q07_category_rankings.csv"
TOP_N = 20
RANKS = (
    ("viewers", "raw_views", "viewer_rank"),
    ("buyers", "raw_purchases", "buyer_rank"),
)


def category_stats(database: Path = DATABASE) -> pd.DataFrame:
    """Check count bounds, unranked zeros, and deterministic tie breaks."""
    data = query(SQL.read_text(encoding="utf-8"), path=database)
    if data.empty or not data.item_category.is_unique:
        raise ValueError("Empty or duplicate categories")
    for metric, weight, rank in RANKS:
        data[rank] = data[rank].astype("Int64")
        eligible = data[metric].gt(0)
        if not (
            data[metric].between(0, data.distinct_users)
            & data[metric].le(data[weight])
            & data[metric].eq(0).eq(data[weight].eq(0))
            & data[rank].notna().eq(eligible)
        ).all():
            raise ValueError(f"Invalid count or ranking for {metric}")
        ordered = data.loc[eligible].sort_values(
            [metric, weight, "item_category"], ascending=[False, False, True]
        )
        if ordered[rank].tolist() != list(range(1, len(ordered) + 1)):
            raise ValueError(f"Incorrect order for {metric}")
    return data


def check_base(data: pd.DataFrame, base: Path) -> None:
    """Compare every category with stage one, including those outside the top 20."""
    fields = [
        "item_category",
        "distinct_items",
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
        raise ValueError("Missing or duplicate categories in category_base")
    ref = ref.set_index("item_category")
    for field in ref.columns:
        expected = data.item_category.map(ref[field])
        if expected.isna().any() or not data[field].eq(expected).all():
            raise ValueError(f"category_base mismatch for {field}")


def rankings(data: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Keep both overall ranks for each category listed in either top-N board."""
    if top_n < 1:
        raise ValueError("top_n must be positive")
    boards = []
    for metric, _, rank in RANKS:
        board = data.loc[data[rank].le(top_n)].sort_values(rank).copy()
        board.insert(0, "metric", metric)
        boards.append(board)
    result = pd.concat(boards, ignore_index=True)
    if result.empty:
        raise ValueError("No browsing or buying activity")
    return result


def run(database: Path = DATABASE, base: Path = BASE, output: Path = OUTPUT) -> None:
    data = category_stats(database)
    check_base(data, base)
    result = rankings(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        result.to_csv(staged, index=False)
        staged.replace(output)
    cols = [
        "item_category",
        "viewer_rank",
        "buyer_rank",
        "viewers",
        "buyers",
        "raw_views",
        "raw_purchases",
    ]
    for metric, _, _ in RANKS:
        board = result.loc[result.metric.eq(metric), cols]
        print(f"\nTop {len(board)} categories by distinct {metric}")
        print(board.to_string(index=False))
    overlap = result.item_category.duplicated().sum()
    print(f"\nOverlap: {overlap} categories")
    print(f"PASS | {len(data):,} categories reconciled | {output}")


if __name__ == "__main__":
    run()
