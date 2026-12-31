"""Build nine historical features and separate user-level labels for windows A/B."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/user_behavior_clean.parquet"
DAILY = ROOT / "results/tables/q02_daily_active_users.csv"
LOCAL = ROOT / "data/interim/features"
REPORT = ROOT / "results/tables/user_features_audit.csv"
CUTOFFS = ("2025-11-28", "2025-12-05")
WEEK = pd.Timedelta(days=7)
KEY = ["cutoff", "user_id"]
FEATURES = [
    "user_active_days_7d",
    "user_buy_share_7d",
    "user_recency_h",
    "user_buy_days_7d",
    "user_events_7d",
    "user_items_7d",
    "user_cats_7d",
    "user_buys_7d",
    "user_cart_items_7d",
]


def read_window(source: Path, cutoff: pd.Timestamp, batch_size: int):
    """Keep one historical week and just the future buyers in memory."""
    start, end = cutoff - WEEK, cutoff + WEEK
    frames = []
    future = set()
    hours = set()
    purchases = 0
    with pq.ParquetFile(source) as reader:
        for batch in reader.iter_batches(batch_size=batch_size):
            ts = batch.column("time")
            bounds = [
                pa.scalar(d.to_pydatetime(), type=ts.type) for d in (start, cutoff, end)
            ]
            # Arrow registers compute kernels dynamically at import time.
            # pylint: disable=no-member
            inside = pc.and_(pc.greater_equal(ts, bounds[0]), pc.less(ts, bounds[2]))
            data = pa.Table.from_batches([batch.filter(inside)])
            if not len(data):
                continue
            hours.update(pc.unique(data["time"]).to_pylist())
            past = pc.less(data["time"], bounds[1])
            part = data.filter(past)
            if len(part):
                frames.append(part)
            buys = data.filter(
                pc.and_(pc.invert(past), pc.equal(data["behavior_type"], 4))
            )
            future.update(pc.unique(buys["user_id"]).to_pylist())
            purchases += pc.sum(buys["behavior_count"]).as_py() or 0
            # pylint: enable=no-member
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    if hours != set(expected.to_pydatetime()):
        raise ValueError("Incomplete hourly coverage in history or label window")
    return pa.concat_tables(frames), future, purchases


def aggregate(history: pa.Table, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Aggregate across batches, keeping IDs as text and counts at raw frequency."""
    ts = history["time"]
    # Arrow compute functions are registered at runtime.
    # pylint: disable=no-member
    if pc.min(ts).as_py() < cutoff - WEEK or pc.max(ts).as_py() >= cutoff:
        raise ValueError("History crosses cutoff or lower bound")
    counts = history["behavior_count"].cast(pa.int64())
    buy = pc.equal(history["behavior_type"], 4)
    cart = pc.equal(history["behavior_type"], 3)
    days = pc.floor_temporal(ts, unit="day")
    table = pa.table(
        {
            "user_id": history["user_id"],
            "event": counts,
            "time": ts,
            "item": history["item_id"],
            "cat": history["item_category"],
            "day": days,
            "buy": pc.if_else(buy, counts, 0),
            "buy_day": pc.if_else(buy, days, None),
            "cart_item": pc.if_else(cart, history["item_id"], None),
        }
    )
    stats = (
        table.group_by("user_id")
        .aggregate(
            [
                ("event", "sum"),
                ("buy", "sum"),
                ("time", "max"),
                ("day", "count_distinct"),
                ("buy_day", "count_distinct"),
                ("cart_item", "count_distinct"),
                ("item", "count_distinct"),
                ("cat", "count_distinct"),
            ]
        )
        .to_pandas()
    )
    out = stats.rename(
        columns={
            "event_sum": "user_events_7d",
            "buy_sum": "user_buys_7d",
            "day_count_distinct": "user_active_days_7d",
            "buy_day_count_distinct": "user_buy_days_7d",
            "cart_item_count_distinct": "user_cart_items_7d",
            "item_count_distinct": "user_items_7d",
            "cat_count_distinct": "user_cats_7d",
        }
    )
    out["cutoff"] = cutoff
    out["user_recency_h"] = (cutoff - out.time_max) // pd.Timedelta(hours=1)
    out["user_buy_share_7d"] = out.user_buys_7d / out.user_events_7d
    return out[KEY + FEATURES].sort_values("user_id").reset_index(drop=True)


def check(
    x: pd.DataFrame,
    daily: pd.DataFrame,
    cutoff: pd.Timestamp,
    keys: int,
    purchases: int,
) -> None:
    """Reconcile only additive Q02 metrics for the relevant dates."""
    dates = pd.date_range(cutoff - WEEK, periods=14)
    selected = daily.loc[daily.index.isin(dates)].sort_index()
    if selected.index.tolist() != dates.tolist():
        raise ValueError("Missing or duplicate Q02 dates")
    hist = selected.iloc[:7]
    if (
        hist.unique_events.sum() != keys
        or hist.raw_events.sum() != x.user_events_7d.sum()
        or hist.raw_purchases.sum() != x.user_buys_7d.sum()
        or hist.dau.sum() != x.user_active_days_7d.sum()
        or hist.buyers.sum() != x.user_buy_days_7d.sum()
        or selected.iloc[7:].raw_purchases.sum() != purchases
    ):
        raise ValueError("Q02 count mismatch")
    if (
        x.duplicated(KEY).any()
        or x.isna().any().any()
        or not (
            x.user_buy_share_7d.between(0, 1)
            & x.user_active_days_7d.between(1, 7)
            & x.user_buy_days_7d.between(0, x.user_active_days_7d)
            & x.user_recency_h.between(1, 168)
            & x.user_items_7d.between(1, x.user_events_7d)
            & x.user_cats_7d.between(1, x.user_items_7d)
            & x.user_cart_items_7d.between(0, x.user_items_7d)
        ).all()
    ):
        raise ValueError("Invalid feature row")


def run(
    source: Path = SOURCE,
    daily_path: Path = DAILY,
    local: Path = LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = CUTOFFS,
) -> None:
    """Publish only after both windows pass. Store targets separately."""
    daily = pd.read_csv(daily_path, parse_dates=["event_date"]).set_index("event_date")
    frames = []
    targets = []
    summary = []
    for date in cutoffs:
        t = pd.Timestamp(date)
        if t != t.normalize():
            raise ValueError("Expected a midnight cutoff")
        history, future, purchases = read_window(source, t, batch_size)
        x = aggregate(history, t)
        check(x, daily, t, len(history), purchases)
        y = x[KEY].copy()
        y["user_buy_next_7d"] = x.user_id.isin(future).astype("int8")
        summary.append(
            dict(
                cutoff=date,
                history_rows=len(history),
                raw_events=x.user_events_7d.sum(),
                users=len(x),
                history_pairs=x.user_items_7d.sum(),
                future_purchase_records=purchases,
                next_week_buyers=y.user_buy_next_7d.sum(),
            )
        )
        frames.append(x)
        targets.append(y)
        del history
    users = pd.concat(frames, ignore_index=True)
    labels = pd.concat(targets, ignore_index=True)
    if users.duplicated(KEY).any() or not users[KEY].equals(labels[KEY]):
        raise ValueError("Duplicate or misaligned user keys")
    result = pd.DataFrame(summary)
    local.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as wd,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        xp = Path(wd) / "user_features_7d.parquet"
        yp = Path(wd) / "user_labels_7d.parquet"
        rp = Path(rd) / report.name
        users.to_parquet(xp, index=False)
        labels.to_parquet(yp, index=False)
        result.to_csv(rp, index=False)
        xp.replace(local / xp.name)
        yp.replace(local / yp.name)
        rp.replace(report)
    print(result.to_string(index=False))
    print(f"PASS | {len(FEATURES)} user features | {len(users):,} user-window rows")
    print(f"Separate feature and target tables: {local}")


if __name__ == "__main__":
    run()
