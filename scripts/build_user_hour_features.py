"""Step 43. Seven-day activity profiles by user and clock hour."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_time_features as hourly
import build_user_features as user

NAME = "user_hour_features_7d.parquet"
REPORT = user.REPORT.with_name("user_hour_features_audit.csv")
KEY = ["cutoff", "user_id", "hour"]
FEATURES = ["uh_event_share_7d", "uh_active_days_7d", "uh_buy_days_7d"]


def check_time(x: pd.DataFrame, local: Path, t: pd.Timestamp) -> None:
    """Match each dated hour before collapsing multiple dates to a clock hour."""
    counts = x.groupby("time").agg(
        hour_buyers=("buyer", "sum"),
        hour_users=("user_id", "size"),
        hour_events=("events", "sum"),
    )
    counts["weekday"] = counts.index.day_of_week + 1
    counts["is_weekend"] = counts.weekday.ge(6).astype("uint8")
    ref = (
        pd.read_parquet(
            local / hourly.NAME,
            columns=["event_hour", *counts.columns],
            filters=[("cutoff", "==", t.to_pydatetime())],
        )
        .set_index("event_hour")
        .sort_index()
    )
    if (
        not ref.index.is_unique
        or list(ref.index) != list(counts.index)
        or ref.isna().any().any()
        or not counts.eq(ref).all().all()
    ):
        raise ValueError("Step 42 dated-hour mismatch")


def profile(x: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Each input row is one distinct user and dated hour from Step 42."""
    if x.duplicated(hourly.BY_USER).any():
        raise ValueError("Duplicate user and dated hour")
    index = pd.MultiIndex.from_product(
        [x.user_id.drop_duplicates().sort_values(), range(24)],
        names=["user_id", "hour"],
    )
    d = (
        x.assign(hour=x.time.dt.hour)
        .groupby(["user_id", "hour"])
        .agg(
            events=("events", "sum"),
            uh_active_days_7d=("time", "size"),
            uh_buy_days_7d=("buyer", "sum"),
        )
        .reindex(index, fill_value=0)
        .reset_index()
    )
    d["cutoff"] = t
    d["uh_event_share_7d"] = d.events / d.groupby("user_id").events.transform("sum")
    totals = d.groupby("user_id").uh_event_share_7d.sum()
    if (
        d.duplicated(KEY).any()
        or d.isna().any().any()
        or not d.uh_event_share_7d.between(0, 1).all()
        or not d.uh_active_days_7d.between(0, 7).all()
        or not d.uh_buy_days_7d.between(0, d.uh_active_days_7d).all()
        or not totals.sub(1).abs().le(1e-12).all()
    ):
        raise ValueError("Invalid user-hour profile")
    by_hour = d.groupby("hour")[["events", "uh_active_days_7d", "uh_buy_days_7d"]].sum()
    expected = x.groupby(x.time.dt.hour).agg(
        events=("events", "sum"),
        uh_active_days_7d=("time", "size"),
        uh_buy_days_7d=("buyer", "sum"),
    )
    if not by_hour.eq(expected).all().all():
        raise ValueError("Clock-hour rollup mismatch")
    for col in ("hour", "uh_active_days_7d", "uh_buy_days_7d"):
        d[col] = d[col].astype("uint8")
    return d[KEY + FEATURES]


def window(source: Path, local: Path, t: pd.Timestamp, size: int):
    """Read only the historical window and two reference feature tables."""
    x = hourly.read_hours(source, t, size)
    hourly.check_users(x, local, t)
    check_time(x, local, t)
    d = profile(x, t)
    row = dict(
        cutoff=t.date(),
        users=x.user_id.nunique(),
        user_hour_rows=len(d),
        active_slots=int(d.uh_active_days_7d.gt(0).sum()),
        buying_slots=int(d.uh_buy_days_7d.gt(0).sum()),
        active_user_hours=int(d.uh_active_days_7d.sum()),
        buyer_hours=int(d.uh_buy_days_7d.sum()),
        raw_events=int(x.events.sum()),
    )
    return d, row


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Validate all windows before replacing outputs."""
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
        print(f"Building user-hour features at {t.date()}...", flush=True)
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
    print(f"PASS | {len(FEATURES)} user-hour features | {len(data):,} rows")
    print(f"Steps 37 and 42 reconciled | 24 hours per active user | {local / NAME}")


if __name__ == "__main__":
    run()
