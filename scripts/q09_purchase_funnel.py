"""Q09. Same-user, same-item funnels with a fixed 168-hour follow-up."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data/processed/google_shopping.sqlite3"
SQL = ROOT / "sql/q09_purchase_funnel.sql"
OUTPUT = ROOT / "results/tables/q09_purchase_funnel.csv"
ACTIONS = {"1": "view", "2": "favorite", "3": "cart", "4": "buy"}
PATHS = [
    "14",
    "34",
    "24",
    "13",
    "12",
    "32",
    "23",
    "134",
    "124",
    "132",
    "123",
    "1324",
    "1234",
]


def read_counts(path: Path) -> pd.DataFrame:
    """Use a read-only main database. SQLite disposes of temp tables on close."""
    setup, marker, statement = SQL.read_text(encoding="utf-8").partition("-- RESULT")
    if not marker:
        raise ValueError("Missing result query")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        first, last, hours = db.execute("""
            SELECT MIN(t.event_hour),MAX(t.event_hour),COUNT(*)
            FROM dim_time t WHERE EXISTS (
                SELECT 1 FROM fact_user_behavior f WHERE f.time_id=t.time_id
            )
        """).fetchone()
        if not hours or hours <= 168:
            raise ValueError("Need a starting hour plus 168 follow-up hours")
        if (pd.Timestamp(last) - pd.Timestamp(first)) != pd.Timedelta(hours=hours - 1):
            raise ValueError("Missing hours in the observed timeline")
        if db.execute("SELECT COUNT(*) FROM dim_time").fetchone()[0] != hours:
            raise ValueError("Unused hours in dim_time would distort the cutoff")
        print("Preparing user-item anchors and action index...", flush=True)
        db.executescript(setup)
        print("Evaluating paths with and without tied hours...", flush=True)
        return pd.read_sql_query(statement, db)


def funnel(database: Path = DATABASE) -> pd.DataFrame:
    """Check nested counts and compute cumulative and conditional rates."""
    df = read_counts(database).set_index("path")
    if not df.index.is_unique or set(df.index) != set(PATHS):
        raise ValueError("Unexpected funnel paths")
    df = df.loc[PATHS].copy()
    prior = []
    for code, row in df.iterrows():
        parent = df.loc[code[:-1]] if len(code) > 2 else None
        prev = int(row.eligible_pairs if parent is None else parent.strict_pairs)
        possible = prev if parent is None else prev + int(parent.tie_only_pairs)
        if not (
            0 <= row.strict_pairs <= prev <= row.eligible_pairs <= row.all_pairs
            and 0 <= row.tie_only_pairs <= possible - row.strict_pairs
        ):
            raise ValueError(f"Inconsistent counts for {code}")
        prior.append(prev)
    if not df.eligible_pairs.sum():
        raise ValueError("No eligible starting pairs")
    df.insert(0, "route", [">".join(ACTIONS[c] for c in k) for k in PATHS])
    df["excluded_pairs"] = df.all_pairs - df.eligible_pairs
    df["prior_pairs"] = prior
    df["not_confirmed_at_step"] = df.prior_pairs - df.strict_pairs
    for key, denom in [("strict_pct", "eligible_pairs"), ("step_pct", "prior_pairs")]:
        df[key] = (100 * df.strict_pairs / df[denom].replace(0, float("nan"))).round(4)
    return df.reset_index()


def run(database: Path = DATABASE, output: Path = OUTPUT) -> None:
    """Export aggregate counts only. Leave any previous report intact on error."""
    df = funnel(database)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        df.to_csv(staged, index=False, float_format="%.4f")
        staged.replace(output)
    fields = [
        "route",
        "eligible_pairs",
        "strict_pairs",
        "tie_only_pairs",
        "strict_pct",
        "step_pct",
    ]
    print(df[fields].to_string(index=False, na_rep="-"))
    print(f"PASS | {len(df)} paths | 168h | {output}")


if __name__ == "__main__":
    run()
