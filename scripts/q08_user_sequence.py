"""Q08. Summarize successive active hours without exporting individual histories."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from shopping_db import DATABASE, query

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql/q08_user_sequence.sql"
TIME_BASE = ROOT / "data/interim/base_tables/time_base.parquet"
OUTPUT = ROOT / "results/tables/q08_user_sequence.csv"

# The terminal hour of each user has no observed successor. Keep it for
# reconciliation and exclude it from denominators for transition probabilities.
SUMMARY = """
WITH timeline AS ({timeline}),
pairs AS (
    SELECT *, CASE
        WHEN next_hour IS NULL THEN 'END'
        WHEN next_gap_h = 1 THEN '1h'
        WHEN next_gap_h <= 6 THEN '2-6h'
        WHEN next_gap_h <= 24 THEN '7-24h'
        ELSE '>24h' END AS gap_band
    FROM timeline
)
SELECT state, COALESCE(next_state, 'END') AS next_state, gap_band,
       COUNT(*) AS user_hours, SUM(step_no = 1) AS starts,
       SUM(bought) AS buyer_hours, SUM(unique_events) AS unique_events,
       SUM(raw_events) AS raw_events,
       SUM(COALESCE(prev_gap_h, 0)) AS prev_gap_sum,
       SUM(COALESCE(next_gap_h, 0)) AS next_gap_sum,
       SUM(CASE WHEN (step_no = 1) <> (prev_hour IS NULL)
                OR (next_state IS NULL) <> (next_hour IS NULL)
                OR prev_gap_h <= 0 OR next_gap_h <= 0 THEN 1 ELSE 0 END) AS errors
FROM pairs
GROUP BY state, next_state, gap_band
ORDER BY state, next_state, gap_band
"""


def sequence_for_user(user_id: str, database: Path = DATABASE) -> pd.DataFrame:
    """Return one local timeline for inspection, using the text identifier as is."""
    if not isinstance(user_id, str) or not user_id:
        raise ValueError("A non-empty text identifier is required")
    return query(SQL.read_text(encoding="utf-8"), (user_id,), path=database)


def summarize(database: Path = DATABASE, base: Path = TIME_BASE) -> pd.DataFrame:
    """Run the window functions in SQLite and only retrieve group totals."""
    timeline = SQL.read_text(encoding="utf-8").strip().removesuffix(";")
    data = query(SUMMARY.format(timeline=timeline), (None,), path=database)
    if data.empty:
        raise ValueError("No user activity")
    users = query("SELECT COUNT(*) AS n FROM dim_user", path=database).at[0, "n"]
    last = data.next_state.eq("END")
    if (
        data.errors.sum()
        or data.starts.sum() != users
        or data.loc[last, "user_hours"].sum() != users
        or data.prev_gap_sum.sum() != data.next_gap_sum.sum()
    ):
        raise ValueError("Broken user sequence boundaries or intervals")
    fields = {
        "user_hours": "distinct_users",
        "buyer_hours": "distinct_buyers",
        "unique_events": "unique_events",
        "raw_events": "raw_events",
    }
    ref = pd.read_parquet(base, columns=list(fields.values()))
    for current, original in fields.items():
        if data[current].sum() != ref[original].sum():
            raise ValueError(f"time_base mismatch for {current}")
    return data[["state", "next_state", "gap_band", "user_hours"]].copy()


def next_purchase(data: pd.DataFrame) -> pd.DataFrame:
    """Denominator: current hours with another observed active hour for this user."""
    pairs = data.loc[data.next_state.ne("END")].copy()
    pairs["next_buy_hours"] = pairs.user_hours.where(
        pairs.next_state.str.contains("buy", regex=False), 0
    )
    out = pairs.groupby("state")[["user_hours", "next_buy_hours"]].sum()
    out = out.rename(columns={"user_hours": "pairs"})
    out["next_buy_pct"] = (100 * out.next_buy_hours / out.pairs).round(2)
    return out.sort_values("pairs", ascending=False)


def run(
    database: Path = DATABASE, base: Path = TIME_BASE, output: Path = OUTPUT
) -> None:
    data = summarize(database, base)
    profile = next_purchase(data)
    total = int(data.user_hours.sum())
    users = int(data.loc[data.next_state.eq("END"), "user_hours"].sum())
    mixed = int(data.loc[data.state.str.contains("+", regex=False), "user_hours"].sum())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        data.to_csv(staged, index=False)
        staged.replace(output)
    print(f"Users: {users:,} | Active user-hours: {total:,}")
    print(f"Mixed user-hours: {mixed:,} ({mixed/total:.2%})")
    print(f"Observed transitions: {total-users:,}")
    print(
        data.groupby("gap_band")
        .user_hours.sum()
        .reindex(["1h", "2-6h", "7-24h", ">24h"], fill_value=0)
        .to_string()
    )
    print("\nPurchase in the next active hour (any item, observed pairs only)")
    print(profile.to_string())
    print(f"PASS | Sequence boundaries and time_base reconciled | {output}")


if __name__ == "__main__":
    run()
