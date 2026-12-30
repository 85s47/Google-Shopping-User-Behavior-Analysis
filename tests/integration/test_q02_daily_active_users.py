"""Q02 integration tests with the actual project schema and synthetic IDs."""

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q02_daily_active_users as q02


class DailyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "fixture.sqlite3"
        self.csv = Path(temp.name) / "daily.csv"
        with closing(sqlite3.connect(self.db)) as conn:
            schema = q02.ROOT / "sql/shopping_schema.sql"
            conn.executescript(schema.read_text(encoding="utf-8"))
            conn.executescript("""
                INSERT INTO dim_user VALUES ('01'), ('1');
                INSERT INTO dim_category VALUES ('9');
                INSERT INTO dim_item VALUES ('7','9'), ('8','9');
                INSERT INTO dim_time VALUES
                    (3,'2025-11-30 00:00:00'),
                    (1,'2025-11-30 23:00:00'),
                    (2,'2025-12-01 00:00:00');
                INSERT INTO fact_user_behavior VALUES
                    ('01',3,'7',4,3), ('01',1,'8',4,2),
                    ('01',1,'8',1,3), ('1',1,'7',2,1),
                    ('01',2,'7',3,2);
            """)

    def test_distinct_users(self):
        daily = q02.daily_activity(self.db)
        self.assertEqual(daily["event_date"].tolist(), ["2025-11-30", "2025-12-01"])
        self.assertEqual(daily["dau"].tolist(), [2, 1])
        self.assertEqual(daily["buyers"].tolist(), [1, 0])
        self.assertEqual(daily["buyer_pct"].tolist(), [50.0, 0.0])
        self.assertEqual(daily["raw_purchases"].tolist(), [5, 0])
        self.assertEqual(daily["unique_events"].tolist(), [4, 1])
        self.assertEqual(daily["raw_events"].tolist(), [9, 2])

    def test_gap_protects_output(self):
        self.csv.write_text("previous", encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute(
                "UPDATE dim_time SET event_hour='2025-12-02 00:00:00' "
                "WHERE time_id=2"
            )
        with self.assertRaisesRegex(ValueError, "Missing"):
            q02.run(self.db, self.csv)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "previous")

    def test_no_purchases(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DELETE FROM fact_user_behavior WHERE behavior_type=4")
        q02.run(self.db, self.csv)
        daily = pd.read_csv(self.csv)
        self.assertEqual(daily["buyers"].tolist(), [0, 0])
        self.assertEqual(daily["dau"].tolist(), [2, 1])
        self.assertNotIn("user_id", daily)

    def test_empty(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DELETE FROM fact_user_behavior")
        with self.assertRaisesRegex(ValueError, "No activity"):
            q02.run(self.db, self.csv)
        self.assertFalse(self.csv.exists())
