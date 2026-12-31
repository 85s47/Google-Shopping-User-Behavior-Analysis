"""Q03: calendar edges, distinct users, and completeness of observed hours."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q03_weekly_active_users as q03


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "fixture.sqlite3"
        self.csv = Path(tmp.name) / "weekly.csv"
        with closing(sqlite3.connect(self.db)) as db:
            schema = q03.ROOT / "sql/shopping_schema.sql"
            db.executescript(schema.read_text(encoding="utf-8"))
            db.executescript("""
                INSERT INTO dim_user VALUES ('07'), ('7');
                INSERT INTO dim_category VALUES ('3');
                INSERT INTO dim_item VALUES ('11','3'), ('12','3');
            """)

    def add_hours(self, hours):
        start = datetime(2025, 12, 29)  # Monday of a week crossing New Year
        with closing(sqlite3.connect(self.db)) as db, db:
            for hour in hours:
                stamp = str(start + timedelta(hours=hour))
                db.execute("INSERT INTO dim_time VALUES (?,?)", (hour, stamp))
                db.execute(
                    "INSERT INTO fact_user_behavior VALUES ('07',?,'11',1,2)", (hour,)
                )

    def test_week_boundary_and_returning_buyers(self):
        self.add_hours(range(-1, 169))
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                INSERT INTO fact_user_behavior VALUES
                    ('07',0,'11',4,3), ('07',167,'12',4,2),
                    ('7',167,'11',3,2), ('07',168,'12',4,1);
            """)
        q03.run(self.db, self.csv)
        result = pd.read_csv(self.csv)
        self.assertEqual(
            result.week_start.tolist(), ["2025-12-22", "2025-12-29", "2026-01-05"]
        )
        self.assertEqual(result.coverage.tolist(), ["partial", "full", "partial"])
        self.assertEqual(result.days_seen.tolist(), [1, 7, 1])
        self.assertEqual(result.wau.tolist(), [1, 2, 1])
        self.assertEqual(result.buyers.tolist(), [0, 1, 1])
        self.assertEqual(result.raw_purchases.tolist(), [0, 5, 1])
        self.assertEqual(result.buyer_pct.tolist(), [0, 50, 100])
        self.assertNotIn("user_id", result)

    def test_missing_hour(self):
        self.add_hours(range(167))
        row = q03.weekly_activity(self.db).iloc[0]
        self.assertEqual(
            (row.days_seen, row.hours_seen, row.coverage), (7, 167, "partial")
        )
        self.assertEqual((row.wau, row.buyers, row.raw_events), (1, 0, 334))

    def test_missing_date_protects_report(self):
        self.add_hours([0, 48])
        self.csv.write_text("previous", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing"):
            q03.run(self.db, self.csv)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "previous")

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "No activity"):
            q03.run(self.db, self.csv)
        self.assertFalse(self.csv.exists())
