"""Hourly user deduplication and peak-date sensitivity using the SQLite schema."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q04_hourly_activity as q04


class HourlyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "hourly.sqlite3"
        self.csv = Path(tmp.name) / "hourly.csv"
        start = datetime(2025, 12, 11)
        with closing(sqlite3.connect(self.db)) as db, db:
            schema = q04.ROOT / "sql/shopping_schema.sql"
            db.executescript(schema.read_text(encoding="utf-8"))
            db.executescript("""
                INSERT INTO dim_user VALUES ('07'), ('7');
                INSERT INTO dim_category VALUES ('2');
                INSERT INTO dim_item VALUES ('4','2'), ('5','2');
            """)
            for h in range(48):
                stamp = str(start + timedelta(hours=h))
                db.execute("INSERT INTO dim_time VALUES (?,?)", (h, stamp))
                db.execute(
                    "INSERT INTO fact_user_behavior VALUES ('07',?,'4',1,2)", (h,)
                )
            db.executescript("""
                INSERT INTO fact_user_behavior VALUES
                    ('07',34,'4',4,3), ('07',34,'5',4,1), ('7',34,'4',2,1);
            """)

    def test_hourly_distinct_and_weighting(self):
        q04.run(self.db, self.csv)
        df = pd.read_csv(self.csv)
        self.assertEqual(len(df), 48)
        self.assertNotIn("user_id", df)
        all_days = df.loc[df.scope.eq("all_days")].set_index("hour")
        ten = all_days.loc[10]
        self.assertEqual((ten.active_user_hours, ten.buyer_hours), (3, 1))
        self.assertEqual((ten.avg_active, ten.avg_buyers), (1.5, 0.5))
        self.assertEqual(ten.raw_purchases, 4)
        self.assertAlmostEqual(ten.buyer_pct, 33.3333)
        self.assertEqual(all_days.loc[9, "buyer_pct"], 0)
        self.assertEqual(all_days.loc[23, "avg_active"], 1)
        others = df.loc[df.scope.eq(q04.EXCLUDED)]
        self.assertTrue(others.days_seen.eq(1).all())
        self.assertTrue(others.avg_active.eq(1).all())
        self.assertEqual(others.raw_purchases.sum(), 0)

    def test_missing_hour_protects_output(self):
        self.csv.write_text("previous", encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id=21")
        with self.assertRaisesRegex(ValueError, "Missing hourly coverage"):
            q04.run(self.db, self.csv)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "previous")

    def test_no_peak_date(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id>=24")
        result = q04.hourly_activity(self.db)
        self.assertEqual(result.scope.unique().tolist(), ["all_days"])
        self.assertEqual(len(result), 24)

    def test_only_peak_date(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id<24")
        result = q04.hourly_activity(self.db)
        self.assertEqual(result.scope.unique().tolist(), ["all_days"])
        self.assertEqual(result.raw_purchases.sum(), 4)
