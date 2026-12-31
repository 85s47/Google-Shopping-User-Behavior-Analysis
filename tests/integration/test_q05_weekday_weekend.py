"""Check calendar groups, weighted buyer shares and incomplete data handling."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q05_weekday_weekend as q05


class DayTypeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "days.sqlite3"
        self.csv = Path(tmp.name) / "days.csv"
        start = datetime(2025, 12, 11)  # Thursday to Sunday.
        with closing(sqlite3.connect(self.db)) as db, db:
            schema = q05.ROOT / "sql/shopping_schema.sql"
            db.executescript(schema.read_text(encoding="utf-8"))
            db.executescript("""
                INSERT INTO dim_user VALUES ('07'), ('7');
                INSERT INTO dim_category VALUES ('2');
                INSERT INTO dim_item VALUES ('4','2'), ('5','2');
            """)
            for hour in range(96):
                stamp = str(start + timedelta(hours=hour))
                db.execute("INSERT INTO dim_time VALUES (?,?)", (hour, stamp))
                db.execute(
                    "INSERT INTO fact_user_behavior VALUES ('07',?,'4',1,2)", (hour,)
                )
            db.executescript("""
                INSERT INTO fact_user_behavior VALUES
                    ('07',24,'4',4,3), ('07',47,'5',4,1), ('7',47,'4',2,1),
                    ('07',48,'5',4,1), ('07',95,'4',4,2);
            """)

    def test_weighting_and_boundaries(self):
        q05.run(self.db, self.csv)
        data = pd.read_csv(self.csv).set_index(["scope", "day_type"])
        self.assertEqual(len(data), 4)
        self.assertNotIn("user_id", data)
        wd = data.loc["all_days", "weekday"]
        self.assertEqual((wd.days_seen, wd.active_user_days, wd.buyer_days), (2, 3, 1))
        self.assertEqual((wd.avg_dau, wd.avg_buyers, wd.avg_purchases), (1.5, 0.5, 2))
        self.assertEqual(wd.buyer_pct, 33.3333)
        self.assertEqual(wd.avg_events, 50.5)
        self.assertEqual(wd.events_per_active_day, 33.67)
        we = data.loc["all_days", "weekend"]
        self.assertEqual((we.days_seen, we.buyer_days, we.raw_purchases), (2, 2, 3))
        self.assertEqual(we.buyer_pct, 100)
        other = data.loc["without_2025_12_12", "weekday"]
        self.assertEqual((other.days_seen, other.buyer_pct), (1, 0))
        self.assertTrue(we.equals(data.loc["without_2025_12_12", "weekend"]))

    def test_weekend_only(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id<48")
        data = q05.compare_days(self.db)
        self.assertEqual(data.scope.tolist(), ["all_days"])
        self.assertEqual(data.day_type.tolist(), ["weekend"])

    def test_peak_only(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute(
                "DELETE FROM fact_user_behavior WHERE time_id NOT BETWEEN 24 AND 47"
            )
        data = q05.compare_days(self.db)
        self.assertEqual(data.scope.tolist(), ["all_days"])
        self.assertEqual(data.buyer_pct.tolist(), [50.0])

    def test_missing_hour_protects_csv(self):
        self.csv.write_text("previous", encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id=55")
        with self.assertRaisesRegex(ValueError, "Incomplete hourly"):
            q05.run(self.db, self.csv)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "previous")
