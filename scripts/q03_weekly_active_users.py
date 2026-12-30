"""Calendar-week active users. Compare only weeks with all 168 hours observed."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from q02_daily_active_users import daily_activity
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q03_weekly_active_users.sql"
OUTPUT = ROOT / "results/tables/q03_weekly_active_users.csv"


def weekly_activity(database: Path = DATABASE) -> pd.DataFrame:
    """Recompute Q02 from the same DB, avoiding dependency on a stale CSV."""
    weekly = query(SQL.read_text(encoding="utf-8"), path=database)
    if weekly.empty:
        raise ValueError("No activity to report")
    daily = daily_activity(database)
    dates = pd.to_datetime(daily["event_date"])
    mondays = dates.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    groups = daily.groupby(mondays, sort=True)
    if weekly["week_start"].tolist() != sorted(groups.groups):
        raise ValueError("Week boundaries disagree with daily dates")
    for row in weekly.itertuples(index=False):
        days = groups.get_group(row.week_start)
        if (row.first_day, row.last_day, row.days_seen) != (
            days.event_date.min(),
            days.event_date.max(),
            len(days),
        ):
            raise ValueError("Observed period disagrees with Q02")
        for field in ("unique_events", "raw_events", "raw_purchases"):
            if getattr(row, field) != days[field].sum():
                raise ValueError(f"Q02 mismatch for {field} in {row.week_start}")
        # Overlapping daily users cannot be added to obtain WAU.
        if not (
            days.dau.max() <= row.wau <= days.dau.sum()
            and days.buyers.max() <= row.buyers <= min(row.wau, days.buyers.sum())
        ):
            raise ValueError(f"Invalid weekly distinct counts in {row.week_start}")
    return weekly


def run(database: Path = DATABASE, output: Path = OUTPUT) -> None:
    """Write only aggregate values after all controls have passed."""
    weekly = weekly_activity(database)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        weekly.to_csv(staged, index=False, float_format="%.4f")
        staged.replace(output)
    cols = [
        "first_day",
        "last_day",
        "days_seen",
        "coverage",
        "wau",
        "buyers",
        "buyer_pct",
        "raw_purchases",
    ]
    print(weekly[cols].to_string(index=False))
    full = weekly.loc[weekly["coverage"].eq("full")]
    print(f"Full weeks: {len(full)} | Partial: {len(weekly) - len(full)}")
    if not full.empty:
        print(f"Mean WAU (full weeks only): {full['wau'].mean():,.2f}")
    print(f"PASS | Q01 and Q02 totals reconciled | {output}")


if __name__ == "__main__":
    run()
