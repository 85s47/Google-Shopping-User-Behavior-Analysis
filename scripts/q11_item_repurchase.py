"""Q11: same-item repurchase on distinct calendar dates, with a 7-day cohort."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q11_item_repurchase.sql"
BASE = ROOT / "data/interim/base_tables/item_base.parquet"
TABLES = ROOT / "results/tables"
MIN_BUYERS = 10


def purchase_pairs(database: Path = DATABASE) -> pd.DataFrame:
    """Keep purchase records at user-item grain until both denominators are known."""
    data = query(SQL.read_text(encoding="utf-8"), path=database)
    if data.empty:
        raise ValueError("No purchases")
    if data.duplicated(["user_id", "item_id"]).any() or data.isna().any().any():
        raise ValueError("Duplicate or incomplete purchase pairs")
    if not (
        data.raw_purchases.ge(data.purchase_hours)
        & data.purchase_hours.ge(data.buy_days)
        & data.buy_days.ge(1)
        & data.repeat_buyer.eq(data.buy_days.ge(2))
        & data.repeat_buyer.eq(data.first_day.lt(data.last_day))
        & data.eligible.isin([0, 1])
        & data.repeat_7d.isin([0, 1])
        & data.repeat_7d.le(data.eligible)
        & data.repeat_7d.le(data.repeat_buyer)
    ).all():
        raise ValueError("Invalid repurchase counts")
    return data


def by_item(data: pd.DataFrame) -> pd.DataFrame:
    """Each pair contributes exactly once to an item's buyer count."""
    items = data.groupby("item_id").agg(
        buyers=("user_id", "size"),
        repeat_buyers=("repeat_buyer", "sum"),
        eligible_buyers=("eligible", "sum"),
        repeat_7d=("repeat_7d", "sum"),
        purchase_hours=("purchase_hours", "sum"),
        raw_purchases=("raw_purchases", "sum"),
    )
    items["repeat_pct"] = 100 * items.repeat_buyers / items.buyers
    items["repeat_7d_pct"] = (
        100 * items.repeat_7d / items.eligible_buyers.where(items.eligible_buyers.gt(0))
    )
    return items.reset_index()


def check_base(items: pd.DataFrame, base: Path) -> None:
    """Reconcile every purchased item, including those below the display cutoff."""
    fields = ["item_id", "distinct_buyers", "unique_purchases", "raw_purchases"]
    chunks = []
    with pq.ParquetFile(base) as reader:
        for batch in reader.iter_batches(columns=fields, batch_size=100_000):
            frame = batch.to_pandas()
            chunks.append(frame.loc[frame.raw_purchases.gt(0)].copy())
    ref = pd.concat(chunks).set_index("item_id")
    if not ref.index.is_unique or set(ref.index) != set(items.item_id):
        raise ValueError("Purchased item IDs differ from item_base")
    for field, source in zip(
        ["buyers", "purchase_hours", "raw_purchases"], fields[1:], strict=True
    ):
        if not items[field].eq(items.item_id.map(ref[source])).all():
            raise ValueError(f"item_base mismatch for {field}")


def summarize(data: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Report distinct users separately from pairs and items."""
    users = data.groupby("user_id").agg(
        first=("first_day", "min"),
        last=("last_day", "max"),
        same_item=("repeat_buyer", "max"),
    )
    rows = [
        (
            "buyers_multiple_dates_any_item",
            users["first"].lt(users["last"]).sum(),
            len(users),
        ),
        ("buyers_repeat_same_item", users.same_item.sum(), len(users)),
        ("pairs_multiple_raw_records", data.raw_purchases.ge(2).sum(), len(data)),
        ("pairs_multiple_hours", data.purchase_hours.ge(2).sum(), len(data)),
        ("pairs_multiple_dates", data.repeat_buyer.sum(), len(data)),
        ("pairs_repeat_7d", data.repeat_7d.sum(), data.eligible.sum()),
        ("items_with_repeat_buyers", items.repeat_buyers.gt(0).sum(), len(items)),
    ]
    result = pd.DataFrame(rows, columns=["metric", "numerator", "denominator"])
    result["pct"] = (
        100 * result.numerator / result.denominator.where(result.denominator.gt(0))
    )
    return result.round(4)


def run(database: Path = DATABASE, base: Path = BASE, output: Path = TABLES) -> None:
    """Export aggregates only after validation. No user IDs are published."""
    pairs = purchase_pairs(database)
    items = by_item(pairs)
    check_base(items, base)
    totals = summarize(pairs, items)
    board = (
        items.loc[items.buyers.ge(MIN_BUYERS)]
        .sort_values(
            ["repeat_buyers", "buyers", "item_id"], ascending=[False, False, True]
        )
        .round(4)
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        summary = Path(folder) / "q11_item_repurchase.csv"
        detail = Path(folder) / "q11_item_repurchase_by_item.csv"
        totals.to_csv(summary, index=False)
        board.to_csv(detail, index=False)
        for path in (summary, detail):
            path.replace(output / path.name)
    print(totals.to_string(index=False))
    print(f"\nItems with at least {MIN_BUYERS} buyers: {len(board):,} | First 10")
    print(board.head(10).to_string(index=False))
    print(f"PASS | {len(items):,} purchased items reconciled with item_base | {output}")


if __name__ == "__main__":
    run()
