"""Read-only access to the Stage 2 database for SQL analysis and pandas."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DATABASE = (
    Path(__file__).resolve().parents[1] / "data/processed/google_shopping.sqlite3"
)


def query(sql: str, params: tuple = (), path: Path = DATABASE) -> pd.DataFrame:
    """Bind parameters and return one query result without creating a missing DB."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        return pd.read_sql_query(sql, db, params=params)


if __name__ == "__main__":
    statement = (
        Path(__file__).resolve().parents[1] / "sql/behavior_totals.sql"
    ).read_text(encoding="utf-8")
    print(query(statement).to_string(index=False))
