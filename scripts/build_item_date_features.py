"""Step 44. Daily item trajectories within each seven-day history window."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# isort: split
import build_item_features as item
import build_time_features as hourly
import build_user_features as user

NAME = "item_date_features_7d.parquet"
REPORT = user.REPORT.with_name("item_date_features_audit.csv")
KEY = ["cutoff", "item_id", "date"]
FEATURES = [
    "item_daily_views",
    "item_daily_buyers",
    "item_view_change",
    "item_daily_users",
]
WEEKLY = ["item_users_7d", "item_buyers_7d", "item_views_7d"]


def daily_block(d: pd.DataFrame, t: pd.Timestamp, ref: pd.DataFrame) -> pd.DataFrame:
    """Receive complete items, verify weekly counts, then fill their calendars."""
    if (
        not d.behavior_type.isin([1, 2, 3, 4]).all()
        or not pd.api.types.is_integer_dtype(d.behavior_count)
        or d.behavior_count.lt(1).any()
        or d.item_id.eq("").any()
        or d.user_id.eq("").any()
    ):
        raise ValueError("Invalid historical event")
    d["date"] = d.time.dt.normalize()
    d["views"] = d.behavior_count.astype("int64").where(d.behavior_type.eq(1), 0)
    d["buyer"] = d.user_id.where(d.behavior_type.eq(4))
    weekly = d.groupby("item_id", sort=True).agg(
        item_users_7d=("user_id", "nunique"),
        item_buyers_7d=("buyer", "nunique"),
        item_views_7d=("views", "sum"),
    )
    if not weekly.index.equals(ref.index) or not weekly.eq(ref).all().all():
        raise ValueError("Step 39 item mismatch")

    dates = pd.date_range(t - user.WEEK, periods=7, freq="D", name="date")
    calendar = pd.MultiIndex.from_product([weekly.index, dates])
    x = (
        d.groupby(["item_id", "date"], sort=False)
        .agg(
            item_daily_views=("views", "sum"),
            item_daily_buyers=("buyer", "nunique"),
            item_daily_users=("user_id", "nunique"),
        )
        .reindex(calendar, fill_value=0)
        .reset_index()
    )
    # Use signed, nullable integers so every window starts with a missing change.
    x["item_view_change"] = (
        x.item_daily_views.astype("Int64").groupby(x.item_id, sort=False).diff()
    )
    x["cutoff"] = t
    if (
        not x.item_daily_buyers.between(0, x.item_daily_users).all()
        or not x.item_view_change.isna().eq(x.date.eq(dates[0])).all()
        or not x.groupby("item_id", sort=False)
        .item_daily_views.sum()
        .equals(weekly.item_views_7d)
    ):
        raise ValueError("Invalid daily item series")
    return x[KEY + FEATURES]


def window(source: Path, local: Path, t: pd.Timestamp, size: int, write):
    """Keep only one week of input and stream complete item blocks to Parquet."""
    clock = ds.field("time")
    start = t - user.WEEK
    history = item.read_sorted(
        source,
        item.IDS + ["time", "behavior_type", "behavior_count"],
        (clock >= start.to_pydatetime()) & (clock < t.to_pydatetime()),
        size,
    )
    hours = pd.date_range(start, t, freq="h", inclusive="left")
    if set(history["time"].unique().to_pylist()) != set(hours.to_pydatetime()):
        raise ValueError("Expected 168 complete clock hours")
    filters = [("cutoff", "==", t.to_pydatetime())]
    ref = (
        pd.read_parquet(
            local / item.OUTPUT.name, columns=["item_id", *WEEKLY], filters=filters
        )
        .set_index("item_id")
        .sort_index()
    )
    if not ref.index.is_unique or ref.index.hasnans or ref.isna().any().any():
        raise ValueError("Invalid Step 39 reference")
    time_ref = (
        pd.read_parquet(
            local / hourly.NAME, columns=["event_hour", "hour_events"], filters=filters
        )
        .set_index("event_hour")
        .sort_index()
    )
    if list(time_ref.index) != list(hours) or time_ref.hour_events.isna().any():
        raise ValueError("Invalid Step 42 hours")
    observed = pd.Series(0, index=hours, dtype="int64")
    stats = dict(
        cutoff=t.date(),
        items=0,
        item_days=0,
        active_item_days=0,
        zero_activity_days=0,
        raw_views=0,
        buyer_item_days=0,
        user_item_days=0,
        first_day_nulls=0,
    )
    offset = 0
    for d in item.blocks(history, size):
        end = offset + d.item_id.nunique()
        x = daily_block(d, t, ref.iloc[offset:end])
        counts = d.behavior_count.astype("int64").groupby(d.time).sum()
        observed += counts.reindex(hours, fill_value=0)
        stats["item_days"] += len(x)
        stats["active_item_days"] += int(x.item_daily_users.gt(0).sum())
        stats["zero_activity_days"] += int(x.item_daily_users.eq(0).sum())
        stats["raw_views"] += int(x.item_daily_views.sum())
        stats["buyer_item_days"] += int(x.item_daily_buyers.sum())
        stats["user_item_days"] += int(x.item_daily_users.sum())
        stats["first_day_nulls"] += int(x.item_view_change.isna().sum())
        write(x)
        offset = end
    stats["items"] = offset
    if (
        offset != len(ref)
        or stats["item_days"] != offset * 7
        or stats["first_day_nulls"] != offset
    ):
        raise ValueError("Incomplete Step 39 calendar")
    if not observed.eq(time_ref.hour_events).all():
        raise ValueError("Step 42 hourly event mismatch")
    return stats


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Publish only after both history and reference checks succeed."""
    dates = [pd.Timestamp(v) for v in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(pd.isna(t) or t.tz is not None or t != t.normalize() for t in dates)
    ):
        raise ValueError("Expected positive batch size and distinct midnight cutoffs")
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        staged = Path(tmp) / NAME
        csv = Path(rd) / report.name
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
                print(f"Building item-date features at {t.date()}...", flush=True)
                rows.append(window(source, local, t, batch_size, write))
        audit = pd.DataFrame(rows)
        total = int(audit.item_days.sum())
        if pq.read_metadata(staged).num_rows != total:
            raise ValueError("Incomplete item-date file")
        audit.to_csv(csv, index=False)
        staged.replace(local / NAME)
        csv.replace(report)
    print(audit.to_string(index=False))
    print(f"PASS | {len(FEATURES)} item-date features | {total:,} rows")
    print(f"Steps 39 and 42 reconciled | 7 days per item | {local/NAME}")


if __name__ == "__main__":
    run()
