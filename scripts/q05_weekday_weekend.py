"""Compare Mon-Fri and Sat-Sun across all dates and after excluding Dec 12."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from q02_daily_active_users import daily_activity
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q05_weekday_weekend.sql"
OUTPUT = ROOT / "results/tables/q05_weekday_weekend.csv"
PEAK = "2025-12-12"
COUNTS = {
    "active_user_days": "dau",
    "buyer_days": "buyers",
    "unique_events": "unique_events",
    "raw_events": "raw_events",
    "raw_purchases": "raw_purchases",
}


def compare_days(database: Path = DATABASE) -> pd.DataFrame:
    """Verify both SQL scopes against a fresh daily series from the same DB."""
    daily = daily_activity(database)
    results = query(SQL.read_text(encoding="utf-8"), path=database)
    weekdays = pd.to_datetime(daily["event_date"]).dt.day_of_week < 5
    daily["day_type"] = weekdays.map({True: "weekday", False: "weekend"})
    scopes = {"all_days": daily}
    other = daily.loc[daily.event_date.ne(PEAK)]
    if 0 < len(other) < len(daily):
        scopes["without_2025_12_12"] = other
    expected = {
        (scope, kind): group
        for scope, subset in scopes.items()
        for kind, group in subset.groupby("day_type")
    }
    keys = list(zip(results["scope"], results["day_type"]))
    if keys != sorted(expected):
        raise ValueError("Missing or duplicate comparison groups")
    for row in results.itertuples(index=False):
        ref = expected[row.scope, row.day_type]
        if row.days_seen != len(ref) or row.hours_seen != 24 * len(ref):
            raise ValueError(
                "Incomplete hourly coverage. Review logs before comparing."
            )
        for field, source in COUNTS.items():
            if getattr(row, field) != ref[source].sum():
                raise ValueError(
                    f"Q02 mismatch: {row.scope} / {row.day_type} / {field}"
                )
        pct = 100 * row.buyer_days / row.active_user_days
        if abs(row.buyer_pct - pct) > 0.00005001:
            raise ValueError("Unexpected buyer share")
    return results


def run(database: Path = DATABASE, output: Path = OUTPUT) -> None:
    """Publish one CSV only after verifying the counts. The two scopes overlap."""
    data = compare_days(database)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        data.to_csv(staged, index=False)
        staged.replace(output)
    fields = [
        "day_type",
        "days_seen",
        "avg_dau",
        "avg_buyers",
        "buyer_pct",
        "avg_events",
        "avg_purchases",
        "events_per_active_day",
    ]
    for scope, group in data.groupby("scope"):
        print(f"\n{scope}")
        print(group[fields].to_string(index=False))
        if len(group) == 2:
            rates = group.set_index("day_type")["buyer_pct"]
            gap = rates["weekday"] - rates["weekend"]
            print(f"Buyer share gap (weekday - weekend): {gap:+.2f} percentage points")
    print(f"PASS | Q01 and Q02 totals reconciled | {output}")


if __name__ == "__main__":
    run()
