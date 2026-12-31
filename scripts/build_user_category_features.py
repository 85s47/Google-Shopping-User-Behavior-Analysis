"""Step 41. User-category profiles from the seven days before each cutoff."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.dataset as ds

# isort: split
import build_category_features as cat
import build_item_features as item
import build_pair_features as pair
import build_user_features as user

NAME = "user_category_features_7d.parquet"
REPORT = user.REPORT.with_name("user_category_features_audit.csv")
IDS = ["user_id", "item_category"]
KEY = ["cutoff", *IDS]
FEATURES = [
    "uc_event_share_7d",
    "uc_cart_items_7d",
    "uc_buy_days_7d",
    "uc_items_7d",
    "uc_recency_h",
]


def aggregate(d: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """The block must contain the entire history of each included user."""
    if d.empty or not d.time.between(t - user.WEEK, t, inclusive="left").all():
        raise ValueError("Outside historical window")
    if (
        d.isna().any().any()
        or not d.behavior_type.isin([1, 2, 3, 4]).all()
        or d.behavior_count.lt(1).any()
    ):
        raise ValueError("Invalid history")
    g = d.assign(
        events=d.behavior_count.astype("int64"),
        cart_item=d.item_id.where(d.behavior_type.eq(3)),
        buy_day=d.time.dt.normalize().where(d.behavior_type.eq(4)),
    )
    x = g.groupby(IDS, as_index=False, sort=True).agg(
        events=("events", "sum"),
        uc_cart_items_7d=("cart_item", "nunique"),
        uc_buy_days_7d=("buy_day", "nunique"),
        uc_items_7d=("item_id", "nunique"),
        latest=("time", "max"),
    )
    x["uc_event_share_7d"] = x.events / x.groupby("user_id").events.transform("sum")
    x["uc_recency_h"] = ((t - x.latest) // pd.Timedelta(hours=1)).astype("int16")
    x["cutoff"] = t
    x["buyer"] = x.uc_buy_days_7d.gt(0)
    return x[KEY + FEATURES + ["events", "buyer"]]


def check_reference(x: pd.DataFrame, local: Path, t: pd.Timestamp) -> None:
    """Compare with historical snapshots only. Never load either label file."""
    users = x.groupby("user_id").agg(
        user_events_7d=("events", "sum"),
        user_cats_7d=("item_category", "size"),
        user_items_7d=("uc_items_7d", "sum"),
        user_cart_items_7d=("uc_cart_items_7d", "sum"),
        user_recency_h=("uc_recency_h", "min"),
    )
    ref = (
        cat.read_ref(local / "user_features_7d.parquet", ["user_id", *users.columns], t)
        .set_index("user_id")
        .sort_index()
    )
    if not users.astype("int64").equals(ref.astype("int64")):
        raise ValueError("Step 37 user mismatch")
    pairs = cat.read_ref(
        local / pair.X_NAME,
        [*IDS, "item_id", "pair_cart_7d", "pair_bought_7d", "pair_recency_h"],
        t,
    )
    if pairs.duplicated(pair.PAIR).any() or pairs.isna().any().any():
        raise ValueError("Invalid Step 38 pairs")
    items = cat.read_ref(local / item.OUTPUT.name, ["item_id", cat.CAT], t)
    if (
        not items.item_id.is_unique
        or items.item_id.size != pairs.item_id.nunique()
        or not pairs.item_id.map(items.set_index("item_id")[cat.CAT])
        .eq(pairs[cat.CAT])
        .all()
    ):
        raise ValueError("Step 39 item mapping mismatch")
    by_pair = pairs.groupby(IDS).agg(
        uc_items_7d=("item_id", "size"),
        uc_cart_items_7d=("pair_cart_7d", "sum"),
        buyer=("pair_bought_7d", "max"),
        uc_recency_h=("pair_recency_h", "min"),
    )
    actual = x.set_index(IDS)[by_pair.columns].sort_index()
    if not by_pair.astype("int64").equals(actual.astype("int64")):
        raise ValueError("Step 38 user-category mismatch")
    categories = x.groupby(cat.CAT).agg(
        cat_events_7d=("events", "sum"),
        cat_users_7d=("user_id", "size"),
        cat_buyers_7d=("buyer", "sum"),
    )
    categories["cat_item_count_7d"] = items.groupby(cat.CAT).size()
    ref = cat.read_ref(local / cat.NAME, [cat.CAT, *categories.columns], t)
    if not categories.equals(ref.set_index(cat.CAT).sort_index()):
        raise ValueError("Step 40 category mismatch")


def window(source: Path, local: Path, t: pd.Timestamp, size: int):
    """Scan one historical week in batches and aggregate in complete user blocks."""
    start = t - user.WEEK
    clock = ds.field("time")
    scan = ds.dataset(str(source), format="parquet").scanner(
        columns=["time", *IDS, "item_id", "behavior_type", "behavior_count"],
        filter=(clock >= start.to_pydatetime()) & (clock < t.to_pydatetime()),
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    )
    history = scan.to_table()
    hours = pd.date_range(start, t, freq="h", inclusive="left")
    if set(history["time"].unique().to_pylist()) != set(hours.to_pydatetime()):
        raise ValueError("Incomplete history")
    x = pd.concat(
        [aggregate(block.to_pandas(), t) for block in pair.user_blocks(history, size)],
        ignore_index=True,
    )
    del history
    error = (x.groupby("user_id").uc_event_share_7d.sum() - 1).abs().max()
    if (
        x.duplicated(KEY).any()
        or x.isna().any().any()
        or error > 1e-12
        or not (
            x.uc_event_share_7d.between(0, 1)
            & x.uc_cart_items_7d.between(0, x.uc_items_7d)
            & x.uc_buy_days_7d.between(0, 7)
            & x.uc_recency_h.between(1, 168)
        ).all()
    ):
        raise ValueError("Invalid user-category features")
    check_reference(x, local, t)
    row = dict(
        cutoff=t.date(),
        users=x.user_id.nunique(),
        categories=x.item_category.nunique(),
        user_category_pairs=len(x),
        raw_events=int(x.events.sum()),
        user_item_pairs=int(x.uc_items_7d.sum()),
        cart_category_pairs=int(x.uc_cart_items_7d.gt(0).sum()),
        buyer_category_pairs=int(x.buyer.sum()),
        multi_day_buyer_pairs=int(x.uc_buy_days_7d.ge(2).sum()),
    )
    return x[KEY + FEATURES], row


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Finish all checks before updating the previous results."""
    dates = [pd.Timestamp(v) for v in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(t != t.normalize() for t in dates)
    ):
        raise ValueError("Expected positive batch size and distinct midnight cutoffs")
    frames = []
    audit = []
    for t in dates:
        print(f"Building user-category features at {t.date()}...", flush=True)
        frame, row = window(source, local, t, batch_size)
        frames.append(frame)
        audit.append(row)
    data = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(audit)
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        out = Path(tmp) / NAME
        csv = Path(rd) / report.name
        data.to_parquet(out, index=False, compression="zstd")
        summary.to_csv(csv, index=False)
        out.replace(local / NAME)
        csv.replace(report)
    print(summary.to_string(index=False))
    print(f"PASS | {len(FEATURES)} user-category features | {len(data):,} rows")
    print(f"Steps 37-40 reconciled | Shares sum to 1 per user | {local/NAME}")


if __name__ == "__main__":
    run()
