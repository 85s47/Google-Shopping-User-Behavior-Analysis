"""Stage 2: build a checked, local SQLite database from the clean hourly events."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/user_behavior_clean.parquet"
DATABASE = ROOT / "data/processed/google_shopping.sqlite3"
FIELDS = (
    "time",
    "user_id",
    "item_id",
    "item_category",
    "behavior_type",
    "behavior_count",
)
DIMS = ("dim_user", "dim_item", "dim_category", "dim_time")
# Snapshot of the reconciled stage-one data. Optional for other input files.
REFERENCE = {
    "dim_user": 10000,
    "dim_item": 2876947,
    "dim_category": 8916,
    "dim_time": 744,
    "unique_events": 6213379,
    "raw_events": 12256906,
    "first_hour": "2025-11-18 00:00:00",
    "last_hour": "2025-12-18 23:00:00",
    "by_code": [
        (1, 5535879, 11550581),
        (2, 239472, 242556),
        (3, 331350, 343564),
        (4, 106678, 120205),
    ],
}


def _stage(
    db: sqlite3.Connection, source: Path, batch_size: int
) -> list[tuple[int, int, int]]:
    """Keep all batches in a file-backed staging table for global key checks."""
    db.execute("""CREATE TEMP TABLE stage (
        event_hour TEXT NOT NULL, user_id TEXT NOT NULL, item_id TEXT NOT NULL,
        item_category TEXT NOT NULL, behavior_type INTEGER NOT NULL,
        behavior_count INTEGER NOT NULL) STRICT""")
    counts = {code: [0, 0] for code in range(1, 5)}
    n = 0
    with pq.ParquetFile(source) as reader, db:
        schema = reader.schema_arrow
        if sorted(schema.names) != sorted(FIELDS):
            raise ValueError("Expected the six stage-one fields")
        ts = schema.field("time").type
        if not pa.types.is_timestamp(ts) or ts.tz is not None:
            raise ValueError("Expected time as a local, timezone-free timestamp")
        if not all(pa.types.is_integer(schema.field(k).type) for k in FIELDS[-2:]):
            raise ValueError("Behavior codes and counts must be integers")
        for b in reader.iter_batches(batch_size=batch_size, columns=list(FIELDS)):
            if any(v.null_count for v in b.columns):
                raise ValueError("Null value in cleaned data")
            times, users, items, cats, codes, weights = b.columns
            # PyArrow registers compute kernels dynamically at import time.
            # pylint: disable=no-member
            if not pc.all(
                pc.equal(times, pc.floor_temporal(times, unit="hour"))
            ).as_py():
                raise ValueError("Input contains a non-hour timestamp")
            for v in (users, items, cats):
                if not (pa.types.is_string(v.type) or pa.types.is_large_string(v.type)):
                    raise ValueError("IDs must be strings")
                if not pc.all(pc.match_substring_regex(v, r"^[0-9]+$")).as_py():
                    raise ValueError("Non-numeric identifier")
            for code, pair in counts.items():
                selected = pc.filter(weights, pc.equal(codes, code))
                pair[0] += len(selected)
                pair[1] += int(pc.sum(selected).as_py() or 0)
            hours = pc.strftime(times, format="%Y-%m-%d %H:00:00")
            # pylint: enable=no-member
            rows = zip(
                *(v.to_pylist() for v in (hours, users, items, cats, codes, weights)),
                strict=True,
            )
            db.executemany("INSERT INTO stage VALUES (?,?,?,?,?,?)", rows)
            n += len(b)
            if n % 1000000 < len(b) or n == reader.metadata.num_rows:
                print(f"Staged {n:,} rows", flush=True)
        if not n or n != reader.metadata.num_rows:
            raise ValueError("Empty or truncated input")
    return [(code, p[0], p[1]) for code, p in counts.items() if p[0]]


def validate(db: sqlite3.Connection) -> dict:
    """Read database controls using SQL, including the two different count units."""
    if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("Foreign key violation")
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity check failed")
    metrics = {k: db.execute(f"SELECT COUNT(*) FROM {k}").fetchone()[0] for k in DIMS}
    first, last = db.execute(
        "SELECT MIN(event_hour), MAX(event_hour) FROM dim_time"
    ).fetchone()
    by_code = db.execute(
        """SELECT behavior_type, COUNT(*), SUM(behavior_count)
        FROM fact_user_behavior GROUP BY behavior_type ORDER BY behavior_type"""
    ).fetchall()
    metrics.update(
        first_hour=first,
        last_hour=last,
        by_code=by_code,
        unique_events=sum(r[1] for r in by_code),
        raw_events=sum(r[2] for r in by_code),
    )
    return metrics


def build(
    source: Path, output: Path, batch_size: int = 100000, check_stage1: bool = False
) -> dict:
    """Build next to the final file, close it, then link without replacing any file."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Existing output protected: {output}")
    if not source.is_file():
        raise FileNotFoundError(source)
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    if sqlite3.sqlite_version_info < (3, 37):
        raise RuntimeError("SQLite 3.37 or newer required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".shopping_") as td:
        path = Path(td) / "building.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-98304")
            db.executescript(
                (ROOT / "sql/shopping_schema.sql").read_text(encoding="utf-8")
            )
            if db.execute("PRAGMA foreign_keys").fetchone() != (1,):
                raise RuntimeError("Foreign key enforcement unavailable")
            expected = _stage(db, source, batch_size)
            print("Building dimensions, facts and indexes...", flush=True)
            db.executescript(
                (ROOT / "sql/shopping_load.sql").read_text(encoding="utf-8")
            )
            print("Checking counts, integrity and references...", flush=True)
            metrics = validate(db)
            if metrics["by_code"] != expected:
                raise ValueError("SQLite totals disagree with Parquet")
            if check_stage1 and metrics != REFERENCE:
                raise ValueError(f"Stage-one totals changed: {metrics}")
        os.link(path, output)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DATABASE)
    parser.add_argument("--batch-size", type=int, default=100000)
    parser.add_argument(
        "--check-stage1", action="store_true", help="Require v1.1.0 control totals"
    )
    args = parser.parse_args()
    try:
        metrics = build(args.source, args.output, args.batch_size, args.check_stage1)
    except (OSError, ValueError, sqlite3.Error) as error:
        raise SystemExit(f"STOP | {error}") from error
    for key in (*DIMS, "unique_events", "raw_events"):
        print(f"{key}: {metrics[key]:,}")
    for code, keys, raw in metrics["by_code"]:
        print(f"Behavior {code}: keys={keys:,}, raw={raw:,}")
    print("Foreign keys: OK | integrity_check: OK")
    print(f"PASS | {args.output} | {args.output.stat().st_size/2**20:.2f} MiB")


if __name__ == "__main__":
    main()
