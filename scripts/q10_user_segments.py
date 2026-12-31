"""Q10: publish two aggregate user profiles, with no individual IDs in the CSV."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q10_user_segments.sql"
BASE = ROOT / "data/interim/base_tables/user_base.parquet"
OUTPUT = ROOT / "results/tables/q10_user_segments.csv"
CORE = ["raw_events", "unique_events", "raw_purchases", "active_days"]
LABELS = {
    "behavior_segment": [
        "lower_high_share",
        "lower_other_buy",
        "lower_no_buy",
        "higher_high_share",
        "higher_other_buy",
        "higher_no_buy",
        "small_sample",
    ],
    "activity_segment": [
        "recent_frequent",
        "recent_other",
        "inactive_7_13",
        "inactive_14plus",
    ],
}


def profiles(database: Path = DATABASE) -> pd.DataFrame:
    """Read user-level results locally for checks before aggregation."""
    data = query(SQL.read_text(encoding="utf-8"), path=database)
    if data.empty or not data.user_id.is_unique or data.user_id.isna().any():
        raise ValueError("Expected one record per observed user")
    if not data.median_events.eq(data.raw_events.median()).all():
        raise ValueError("Incorrect activity median")
    if not (
        data.raw_events.ge(data.unique_events)
        & data.raw_purchases.between(0, data.raw_events)
        & data.buy_days.between(0, data.active_days)
        & data.buy_days.le(data.raw_purchases)
        & data.buy_days.eq(0).eq(data.raw_purchases.eq(0))
        & data.since_buy_days.isna().eq(data.raw_purchases.eq(0))
        & data.inactive_days.ge(0)
        & (data.since_buy_days.isna() | data.since_buy_days.ge(data.inactive_days))
    ).all():
        raise ValueError("Inconsistent activity metrics")
    for key, labels in LABELS.items():
        if not data[key].isin(labels).all():
            raise ValueError(f"Unexpected label in {key}")
    return data


def check_base(data: pd.DataFrame, base: Path) -> None:
    """Verify counts and elapsed calendar days against the stage-one user table."""
    ref = pd.read_parquet(base, columns=["user_id", "last_hour", *CORE])
    if not ref.user_id.is_unique or set(ref.user_id) != set(data.user_id):
        raise ValueError("Missing or duplicate IDs in user_base")
    last = ref.last_hour.dt.normalize()
    ref["inactive_days"] = (last.max() - last).dt.days
    ref = ref.set_index("user_id")
    for col in [*CORE, "inactive_days"]:
        expected = data.user_id.map(ref[col])
        if expected.isna().any() or not expected.eq(data[col]).all():
            raise ValueError(f"user_base mismatch for {col}")


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    """Each segmentation covers the same population. Never sum across panels."""
    frames = []
    for key, labels in LABELS.items():
        grouped = data.groupby(key).agg(
            users=("user_id", "size"),
            buyers=("raw_purchases", lambda s: int(s.gt(0).sum())),
            raw_events=("raw_events", "sum"),
            raw_purchases=("raw_purchases", "sum"),
            avg_active_days=("active_days", "mean"),
            avg_buy_days=("buy_days", "mean"),
            avg_inactive_days=("inactive_days", "mean"),
        )
        grouped = grouped.reindex([label for label in labels if label in grouped.index])
        if (
            grouped.users.sum() != len(data)
            or grouped.buyers.sum() != data.raw_purchases.gt(0).sum()
            or grouped.raw_events.sum() != data.raw_events.sum()
            or grouped.raw_purchases.sum() != data.raw_purchases.sum()
        ):
            raise ValueError(f"Totals do not reconcile for {key}")
        grouped["user_pct"] = 100 * grouped.users / len(data)
        grouped["avg_events"] = grouped.raw_events / grouped.users
        grouped["avg_purchases"] = grouped.raw_purchases / grouped.users
        grouped["purchase_event_pct"] = 100 * grouped.raw_purchases / grouped.raw_events
        grouped["buyer_pct"] = 100 * grouped.buyers / grouped.users
        grouped["median_events_cutoff"] = data.median_events.iloc[0]
        grouped.insert(0, "panel", key)
        frames.append(grouped.rename_axis("segment").reset_index())
    return pd.concat(frames, ignore_index=True).round(4)


def sensitivity(data: pd.DataFrame) -> dict[float, int]:
    """Vary only the purchase-event threshold for lower-volume users."""
    eligible = data.loc[
        data.raw_events.ge(20)
        & data.raw_events.lt(data.median_events)
        & data.buy_days.ge(2)
    ]
    return {
        pct: int((100 * eligible.raw_purchases >= pct * eligible.raw_events).sum())
        for pct in (1.5, 2.0, 2.5)
    }


def run(database: Path = DATABASE, base: Path = BASE, output: Path = OUTPUT) -> None:
    data = profiles(database)
    check_base(data, base)
    result = summarize(data)
    counts = sensitivity(data)
    if counts[2.0] != data.behavior_segment.eq("lower_high_share").sum():
        raise ValueError("Inconsistent lower-volume high-share segment")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        result.to_csv(staged, index=False)
        staged.replace(output)
    print(f"Users: {len(data):,} | Median events: {data.median_events.iloc[0]:g}")
    cols = [
        "segment",
        "users",
        "user_pct",
        "avg_events",
        "avg_buy_days",
        "purchase_event_pct",
        "buyer_pct",
    ]
    for panel, frame in result.groupby("panel", sort=False):
        print(f"\n{panel}")
        print(frame[cols].round(2).to_string(index=False))
    print("\nLower-volume group by purchase-event threshold")
    for cutoff, users in counts.items():
        print(f"{cutoff:.1f}% | {users:,} users")
    print(f"PASS | Both panels reconciled with user_base | {output}")


if __name__ == "__main__":
    run()
