"""Q04: hourly activity and sensitivity to the peak date identified in Q02."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from q02_daily_active_users import daily_activity
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q04_hourly_activity.sql"
OUTPUT = ROOT / "results/tables/q04_hourly_activity.csv"
PEAK_DATE = "2025-12-12"
EXCLUDED = "without_2025_12_12"


def hourly_activity(database: Path = DATABASE) -> pd.DataFrame:
    """Verify each scope against the daily series and enforce complete hours."""
    daily = daily_activity(database)
    hourly = query(SQL.read_text(encoding="utf-8"), path=database)
    others = daily.loc[daily["event_date"].ne(PEAK_DATE)]
    controls = {"all_days": daily}
    if 0 < len(others) < len(daily):
        controls[EXCLUDED] = others
    else:
        hourly = hourly.loc[hourly["scope"].eq("all_days")]
    for scope, ref in controls.items():
        data = hourly.loc[hourly["scope"].eq(scope)]
        if (
            data["hour"].tolist() != list(range(24))
            or not data["days_seen"].eq(len(ref)).all()
        ):
            raise ValueError(f"Missing hourly coverage for {scope}")
        for field in ("unique_events", "raw_events", "raw_purchases"):
            if data[field].sum() != ref[field].sum():
                raise ValueError(f"Q02 mismatch: {scope} / {field}")
        if not (
            data["active_user_hours"].between(len(ref), data["unique_events"])
            & data["buyer_hours"].between(0, data["active_user_hours"])
            & data["buyer_hours"].le(data["raw_purchases"])
        ).all():
            raise ValueError(f"Invalid user-hour counts for {scope}")
    return hourly


def run(database: Path = DATABASE, output: Path = OUTPUT) -> None:
    """Publish only after validation. The two scopes overlap and are not additive."""
    hourly = hourly_activity(database)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        hourly.to_csv(staged, index=False)
        staged.replace(output)
    columns = ["hour", "avg_active", "avg_buyers", "buyer_pct", "raw_purchases"]
    print(hourly.loc[hourly["scope"].eq("all_days"), columns].to_string(index=False))
    for scope, data in hourly.groupby("scope"):
        print(f"\n{scope} | {data['days_seen'].iloc[0]} days")
        for field in ("avg_active", "avg_buyers", "buyer_pct"):
            high = data[field].max()
            hours = data.loc[data[field].eq(high), "hour"]
            peak = ", ".join(f"{hour:02}:00" for hour in hours)
            print(f"Peak {field}: {high} | {peak}")
    print(f"PASS | Q01 and Q02 totals reconciled | {output}")


if __name__ == "__main__":
    run()
