"""Step 42. Five historical features per dated hour and prediction cutoff."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.dataset as ds

# isort: split
import build_user_features as user

NAME = "time_features_7d.parquet"
BASE = user.ROOT / "data/interim/base_tables/time_base.parquet"
REPORT = user.REPORT.with_name("time_features_audit.csv")
KEY = ["cutoff", "event_hour"]
FEATURES = ["weekday", "is_weekend", "hour_buyers", "hour_users", "hour_events"]
BY_USER = ["time", "user_id"]


def read_hours(source: Path, t: pd.Timestamp, size: int) -> pd.DataFrame:
    """Reduce batches to user-hours, then combine keys split across batches."""
    start = t - user.WEEK
    clock = ds.field("time")
    scan = ds.dataset(str(source), format="parquet").scanner(
        columns=[*BY_USER, "behavior_type", "behavior_count"],
        filter=(clock >= start.to_pydatetime()) & (clock < t.to_pydatetime()),
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    )
    parts = []
    for batch in scan.to_batches():
        if not len(batch):
            continue
        d = batch.to_pandas()
        if (
            d.isna().any().any()
            or d.user_id.eq("").any()
            or not d.behavior_type.isin([1, 2, 3, 4]).all()
            or not pd.api.types.is_integer_dtype(d.behavior_count)
            or d.behavior_count.lt(1).any()
        ):
            raise ValueError("Invalid historical event")
        d["events"] = d.behavior_count.astype("int64")
        d["buys"] = d.events.where(d.behavior_type.eq(4), 0)
        parts.append(d.groupby(BY_USER, sort=False)[["events", "buys"]].sum())
    if not parts:
        raise ValueError("Empty history")
    x = pd.concat(parts).groupby(level=BY_USER).sum().reset_index()
    expected = pd.date_range(start, t, freq="h", inclusive="left")
    if list(x.time.unique()) != list(expected):
        raise ValueError("Expected 168 complete clock hours")
    x["buyer"] = x.buys.gt(0)
    x["day"] = x.time.dt.normalize()
    return x


def check_users(x: pd.DataFrame, local: Path, t: pd.Timestamp) -> None:
    """Check counts at user granularity without loading any labels."""
    actual = x.groupby("user_id").agg(
        user_events_7d=("events", "sum"),
        user_buys_7d=("buys", "sum"),
        user_active_days_7d=("day", "nunique"),
    )
    actual["user_buy_days_7d"] = (
        x.loc[x.buyer]
        .groupby("user_id")
        .day.nunique()
        .reindex(actual.index, fill_value=0)
    )
    ref = (
        pd.read_parquet(
            local / "user_features_7d.parquet",
            columns=["user_id", *actual.columns],
            filters=[("cutoff", "==", t.to_pydatetime())],
        )
        .set_index("user_id")
        .sort_index()
    )
    if (
        not ref.index.is_unique
        or not actual.index.equals(ref.index)
        or ref.isna().any().any()
        or not actual.eq(ref).all().all()
    ):
        raise ValueError("Step 37 user mismatch")


def window(source: Path, base: Path, local: Path, t: pd.Timestamp, size: int):
    """Build from historical events. Use time_base only as a reference."""
    x = read_hours(source, t, size)
    check_users(x, local, t)
    h = x.groupby("time").agg(
        distinct_buyers=("buyer", "sum"),
        distinct_users=("user_id", "size"),
        raw_events=("events", "sum"),
        raw_purchases=("buys", "sum"),
    )
    ref = (
        pd.read_parquet(
            base,
            columns=["time", *h.columns],
            filters=[
                ("time", ">=", (t - user.WEEK).to_pydatetime()),
                ("time", "<", t.to_pydatetime()),
            ],
        )
        .set_index("time")
        .sort_index()
    )
    if (
        not ref.index.is_unique
        or list(h.index) != list(ref.index)
        or ref.isna().any().any()
        or not h.eq(ref).all().all()
    ):
        raise ValueError("Hourly time_base mismatch")
    out = h.rename(
        columns={
            "distinct_buyers": "hour_buyers",
            "distinct_users": "hour_users",
            "raw_events": "hour_events",
        }
    )
    out["cutoff"] = t
    out["event_hour"] = h.index
    out["weekday"] = (h.index.day_of_week + 1).astype("uint8")
    out["is_weekend"] = out.weekday.ge(6).astype("uint8")
    row = dict(
        cutoff=t.date(),
        hours=len(out),
        weekend_hours=int(out.is_weekend.sum()),
        users=x.user_id.nunique(),
        active_user_hours=len(x),
        buyer_hours=int(x.buyer.sum()),
        raw_events=int(x.events.sum()),
        raw_purchases=int(x.buys.sum()),
    )
    return out[KEY + FEATURES].reset_index(drop=True), row


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
    base: Path = BASE,
) -> None:
    """Publish only after all requested windows reconcile."""
    dates = [pd.Timestamp(v) for v in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(pd.isna(t) or t.tz is not None or t != t.normalize() for t in dates)
    ):
        raise ValueError("Expected positive batch size and distinct midnight cutoffs")
    frames = []
    audit = []
    for t in dates:
        print(f"Building time features at {t.date()}...", flush=True)
        frame, row = window(source, base, local, t, batch_size)
        frames.append(frame)
        audit.append(row)
    data = pd.concat(frames, ignore_index=True)
    if (
        data.duplicated(KEY).any()
        or data.isna().any().any()
        or not data.hour_buyers.between(0, data.hour_users).all()
        or not data.hour_users.between(1, data.hour_events).all()
        or not data.groupby("cutoff").is_weekend.sum().eq(48).all()
    ):
        raise ValueError("Invalid hourly features")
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
    print(f"PASS | {len(FEATURES)} time features | {len(data):,} rows")
    print(f"time_base and Step 37 reconciled | {local / NAME}")


if __name__ == "__main__":
    run()
