"""Run Q02 from the repository root and reconcile the daily totals with Q01."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q02_daily_active_users.sql"
OUTPUT = ROOT / "results/tables/q02_daily_active_users.csv"


def daily_activity(database: Path = DATABASE) -> pd.DataFrame:
    """Require an observed row for every date between the first and last."""
    daily = query(SQL.read_text(encoding="utf-8"), path=database)
    if daily.empty:
        raise ValueError("No activity to report")
    dates = daily["event_date"].tolist()
    calendar = pd.date_range(dates[0], dates[-1]).strftime("%Y-%m-%d").tolist()
    if dates != calendar:
        raise ValueError("Missing or repeated dates. Check input coverage.")
    if not (
        daily["buyers"].between(0, daily["dau"])
        & daily["buyers"].le(daily["raw_purchases"])
        & daily["raw_purchases"].le(daily["raw_events"])
        & daily["dau"].between(1, daily["unique_events"])
        & daily["unique_events"].le(daily["raw_events"])
    ).all():
        raise ValueError("Invalid daily activity counts")

    controls = query(
        (ROOT / "sql/behavior_totals.sql").read_text(encoding="utf-8"), path=database
    )
    for key in ("unique_events", "raw_events"):
        if daily[key].sum() != controls[key].sum():
            raise ValueError(f"Q01 mismatch for {key}")
    purchases = controls.loc[controls["behavior_type"].eq(4), "raw_events"]
    if daily["raw_purchases"].sum() != purchases.sum():
        raise ValueError("Q01 mismatch for purchases")
    return daily


def run(database: Path = DATABASE, output: Path = OUTPUT) -> None:
    """Only publish the aggregate CSV after all checks pass."""
    daily = daily_activity(database)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        daily.to_csv(staged, index=False, float_format="%.4f")
        staged.replace(output)
    print(daily.to_string(index=False))
    print(f"Days: {len(daily)} | Mean DAU: {daily['dau'].mean():,.2f}")
    for label, value in (("Peak", daily["dau"].max()), ("Low", daily["dau"].min())):
        dates = daily.loc[daily["dau"].eq(value), "event_date"]
        print(f"{label} DAU: {value:,} | {', '.join(dates)}")
    print(f"PASS | Q01 totals reconciled | {output}")


if __name__ == "__main__":
    run()
