"""Rank items by distinct viewers and distinct buyers in the full observation window."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q06_item_rankings.sql"
OUTPUT = ROOT / "results/tables/q06_item_rankings.csv"
ITEM_BASE = ROOT / "data/interim/base_tables/item_base.parquet"
TOP_N = 20


def item_rankings(database: Path = DATABASE, top_n: int = TOP_N) -> pd.DataFrame:
    """Rank only items with at least one person for that metric."""
    if top_n < 1:
        raise ValueError("top_n must be positive")
    result = query(SQL.read_text(encoding="utf-8"), (top_n,), database)
    if result.empty:
        raise ValueError("No items with views or purchases")
    for metric, weight in (("viewers", "raw_views"), ("buyers", "raw_purchases")):
        board = result[result.metric.eq(metric)]
        if board.empty:
            continue
        order = board.sort_values(
            [metric, weight, "item_id"], ascending=[False, False, True]
        )
        if (
            len(board) > top_n
            or board.position.tolist() != list(range(1, len(board) + 1))
            or not board.item_id.is_unique
            or not board[metric].gt(0).all()
            or not board.item_id.equals(order.item_id)
        ):
            raise ValueError(f"Invalid ranking for {metric}")
    if not (
        result.viewers.between(0, result.distinct_users)
        & result.buyers.between(0, result.distinct_users)
        & result.viewers.le(result.raw_views)
        & result.buyers.le(result.raw_purchases)
    ).all():
        raise ValueError("Inconsistent user and behavior counts")
    return result


def check_base(result: pd.DataFrame, base: Path) -> None:
    """Check reported items against stage one in batches."""
    fields = [
        "item_id",
        "item_category",
        "distinct_users",
        "distinct_buyers",
        "raw_views",
        "raw_purchases",
    ]
    keys = set(result.item_id)
    chunks = []
    with pq.ParquetFile(base) as reader:
        for batch in reader.iter_batches(columns=fields, batch_size=100_000):
            frame = batch.to_pandas()
            rows = frame[frame.item_id.isin(keys)]
            if not rows.empty:
                chunks.append(rows.copy())
    if not chunks:
        raise ValueError("No matching items in item_base")
    ref = pd.concat(chunks).rename(columns={"distinct_buyers": "buyers"})
    if not ref.item_id.is_unique or set(ref.item_id) != keys:
        raise ValueError("Missing or duplicate items in item_base")
    indexed = ref.set_index("item_id")
    for field in indexed.columns:
        expected = result.item_id.map(indexed[field])
        if expected.isna().any() or not result[field].eq(expected).all():
            raise ValueError(f"item_base mismatch for {field}")


def run(
    database: Path = DATABASE, base: Path = ITEM_BASE, output: Path = OUTPUT
) -> None:
    """Verify both rankings before publishing the CSV."""
    data = item_rankings(database)
    check_base(data, base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        data.to_csv(staged, index=False)
        staged.replace(output)
    for name in ("viewers", "buyers"):
        board = data.loc[data.metric.eq(name)].drop(columns="metric")
        print(f"\nTop {len(board)} by distinct {name}")
        print(board.to_string(index=False))
    overlap = data.loc[data.item_id.duplicated(), "item_id"].tolist()
    print(f"\nOverlap: {len(overlap)} | {', '.join(overlap) or 'none'}")
    print(f"PASS | Listed items reconciled with item_base | {output}")


if __name__ == "__main__":
    run()
