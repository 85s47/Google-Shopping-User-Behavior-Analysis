"""Step 39. Six historical item features, with full Step 38 pair reconciliation."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# isort: split
import build_pair_features as pair
import build_user_features as user

OUTPUT = user.LOCAL / "item_features_7d.parquet"
REFERENCE = user.LOCAL / pair.X_NAME
REPORT = user.REPORT.with_name("item_features_audit.csv")
KEY = ["cutoff", "item_id"]
FEATURES = [
    "item_users_7d",
    "item_buyer_share_7d",
    "item_repeat_share_7d",
    "item_views_7d",
    "item_buyers_7d",
    "item_cart_users_7d",
]
IDS = ["item_id", "user_id"]
REF_COLS = IDS + ["item_category", "pair_views_7d", "pair_cart_7d", "pair_bought_7d"]


def read_sorted(path: Path, columns: list[str], predicate, size: int) -> pa.Table:
    """Filter before sorting. Retain only one window and the required columns."""
    data = ds.dataset(str(path), format="parquet")
    scan = data.scanner(
        columns=columns,
        filter=predicate,
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    )
    selected = scan.to_table()
    if not len(selected) or any(col.null_count for col in selected.columns):
        raise ValueError(f"Missing window or nulls in {path.name}")
    return selected.sort_by([(col, "ascending") for col in IDS])


def blocks(history: pa.Table, size: int):
    """Partition only between items so a repeat buyer cannot span writes."""
    items = history["item_id"]
    left = 0
    while left < len(history):
        right = min(left + size, len(history))
        while right < len(history) and items[right - 1].as_py() == items[right].as_py():
            right += 1
        yield history.slice(left, right - left).to_pandas()
        left = right


def user_items(d: pd.DataFrame) -> pd.DataFrame:
    """Recover buyer-day counts from the original hour keys, not active days."""
    if not d.behavior_type.isin([1, 2, 3, 4]).all() or d.behavior_count.lt(1).any():
        raise ValueError("Invalid historical behavior")
    if d.groupby("item_id", sort=False).item_category.nunique().ne(1).any():
        raise ValueError("Conflicting categories for one item")
    d["views"] = d.behavior_count.astype("int64").where(d.behavior_type.eq(1), 0)
    d["cart"] = d.behavior_type.eq(3)
    d["buy_date"] = d.time.dt.normalize().where(d.behavior_type.eq(4))
    p = d.groupby(IDS, sort=True, as_index=False).agg(
        item_category=("item_category", "first"),
        pair_views_7d=("views", "sum"),
        pair_cart_7d=("cart", "max"),
        buy_days=("buy_date", "nunique"),
    )
    p["pair_cart_7d"] = p.pair_cart_7d.astype("int8")
    p["pair_bought_7d"] = p.buy_days.gt(0).astype("int8")
    p["repeat_buyer"] = p.buy_days.ge(2)
    return p


def aggregate(p: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Ratios are fractions. No buyers implies an undefined repeat share."""
    x = p.groupby("item_id", sort=True, as_index=False).agg(
        item_category=("item_category", "first"),
        item_users_7d=("user_id", "size"),
        item_views_7d=("pair_views_7d", "sum"),
        item_buyers_7d=("pair_bought_7d", "sum"),
        item_cart_users_7d=("pair_cart_7d", "sum"),
        repeats=("repeat_buyer", "sum"),
    )
    for col in ["item_users_7d", "item_buyers_7d", "item_cart_users_7d"]:
        x[col] = x[col].astype("int64")
    x["cutoff"] = t
    buyers = x.item_buyers_7d
    x["item_buyer_share_7d"] = buyers / x.item_users_7d
    x["item_repeat_share_7d"] = x.repeats / buyers.where(buyers.gt(0))
    if (
        x.duplicated(KEY).any()
        or not (
            x.item_buyer_share_7d.between(0, 1)
            & x.item_cart_users_7d.between(0, x.item_users_7d)
            & x.repeats.between(0, buyers)
            & x.item_repeat_share_7d.isna().eq(buyers.eq(0))
        ).all()
    ):
        raise ValueError("Invalid item features")
    return x


def window(source, reference, t, batch_size, write):
    start = t - user.WEEK
    clock = ds.field("time")
    history = read_sorted(
        source,
        IDS + ["item_category", "time", "behavior_type", "behavior_count"],
        (clock >= start.to_pydatetime()) & (clock < t.to_pydatetime()),
        batch_size,
    )
    expected = pd.date_range(start, t, freq="h", inclusive="left")
    if set(history["time"].unique().to_pylist()) != set(expected.to_pydatetime()):
        raise ValueError("Missing hours in historical window")
    ref = read_sorted(
        reference, REF_COLS, ds.field("cutoff") == t.to_pydatetime(), batch_size
    )
    stats = dict(
        cutoff=t.date(),
        items=0,
        interacting_pairs=0,
        raw_views=0,
        cart_pairs=0,
        buyer_pairs=0,
        repeat_pairs=0,
        items_with_buyers=0,
        items_with_repeat_buyers=0,
    )
    for d in blocks(history, batch_size):
        p = user_items(d)
        matched = ref.slice(stats["interacting_pairs"], len(p)).to_pandas()
        if len(matched) != len(p) or any(
            not p[c].eq(matched[c]).all() for c in REF_COLS
        ):
            raise ValueError("Step 38 pair features mismatch")
        x = aggregate(p, t)
        stats["items"] += len(x)
        stats["interacting_pairs"] += int(x.item_users_7d.sum())
        stats["raw_views"] += int(x.item_views_7d.sum())
        stats["cart_pairs"] += int(x.item_cart_users_7d.sum())
        stats["buyer_pairs"] += int(x.item_buyers_7d.sum())
        stats["repeat_pairs"] += int(x.repeats.sum())
        stats["items_with_buyers"] += int(x.item_buyers_7d.gt(0).sum())
        stats["items_with_repeat_buyers"] += int(x.repeats.gt(0).sum())
        write(x[KEY + ["item_category"] + FEATURES])
    if stats["interacting_pairs"] != len(ref):
        raise ValueError("Unexpected extra Step 38 pairs")
    return stats


def run(
    source: Path = user.SOURCE,
    reference: Path = REFERENCE,
    output: Path = OUTPUT,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Never read label files. Check all windows before publishing the result."""
    dates = [pd.Timestamp(s) for s in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(t != t.normalize() for t in dates)
    ):
        raise ValueError("Expected positive batch size and distinct midnight cutoffs")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        staged = Path(tmp) / output.name
        summary = Path(rd) / report.name
        with ExitStack() as stack:
            writer = None

            def write(frame):
                nonlocal writer
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(staged, table.schema, compression="zstd")
                    )
                writer.write_table(table)

            rows = []
            for t in dates:
                print(f"Building item features at {t.date()}...", flush=True)
                rows.append(window(source, reference, t, batch_size, write))
        audit = pd.DataFrame(rows)
        total = int(audit["items"].sum())
        if pq.read_metadata(staged).num_rows != total:
            raise ValueError("Incomplete item file")
        audit.to_csv(summary, index=False)
        staged.replace(output)
        summary.replace(report)
    print(audit.to_string(index=False))
    print(f"PASS | {len(FEATURES)} item features | {total:,} item-window rows")
    print(f"Step 38 pairs reconciled | {output}")


if __name__ == "__main__":
    run()
