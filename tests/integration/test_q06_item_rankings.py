"""Q06 ranking tests on synthetic hourly behavior with text identifiers."""

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q06_item_rankings as q06


class RankingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "items.sqlite3"
        self.base = Path(temp.name) / "items.parquet"
        self.csv = Path(temp.name) / "result.csv"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript((q06.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_user VALUES ('01'), ('1'), ('2');
                INSERT INTO dim_category VALUES ('7');
                INSERT INTO dim_item VALUES
                    ('03','7'),('3','7'),('4','7'),('5','7'),('6','7');
                INSERT INTO dim_time VALUES
                    (1,'2025-12-11 23:00:00'), (2,'2025-12-12 00:00:00');
                INSERT INTO fact_user_behavior VALUES
                    ('01',1,'03',1,3),('01',2,'03',1,6),('1',2,'03',3,1),
                    ('01',1,'3',1,9),('2',1,'3',4,5),('2',2,'3',4,1),
                    ('1',1,'4',1,1),('01',2,'4',1,1),
                    ('1',1,'5',4,1),('01',1,'5',4,1),
                    ('01',1,'6',2,30);
            """)
        self.reference = pd.DataFrame(
            [
                ["03", "7", 2, 0, 9, 0],
                ["3", "7", 2, 1, 9, 6],
                ["4", "7", 2, 0, 2, 0],
                ["5", "7", 2, 2, 0, 2],
                ["6", "7", 1, 0, 0, 0],
            ],
            columns=[
                "item_id",
                "item_category",
                "distinct_users",
                "distinct_buyers",
                "raw_views",
                "raw_purchases",
            ],
        )
        self.reference.to_parquet(self.base, index=False)

    def test_people_and_actions(self):
        q06.run(self.db, self.base, self.csv)
        data = pd.read_csv(self.csv, dtype={"item_id": str})
        views = data[data.metric.eq("viewers")]
        buys = data[data.metric.eq("buyers")]
        self.assertEqual(views.item_id.tolist(), ["4", "03", "3"])
        self.assertEqual(views.viewers.tolist(), [2, 1, 1])
        self.assertEqual(buys.item_id.tolist(), ["5", "3"])
        self.assertEqual(buys.buyers.tolist(), [2, 1])
        self.assertEqual(buys.raw_purchases.tolist(), [2, 6])
        self.assertNotIn("user_id", data)

    def test_cutoff_and_tiebreak(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT INTO fact_user_behavior VALUES ('01',2,'3',1,1)")
        ranked = q06.item_rankings(self.db, 2)
        self.assertEqual(
            ranked[ranked.metric.eq("viewers")].item_id.tolist(), ["4", "3"]
        )
        with self.assertRaises(ValueError):
            q06.item_rankings(self.db, 0)

    def test_no_purchases(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE behavior_type=4")
        self.assertEqual(set(q06.item_rankings(self.db).metric), {"viewers"})

    def test_stale_item_base(self):
        self.csv.write_text("previous", encoding="utf-8")
        self.reference.loc[0, "raw_views"] = 99
        self.reference.to_parquet(self.base, index=False)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            q06.run(self.db, self.base, self.csv)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "previous")

    def test_empty(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior")
        with self.assertRaisesRegex(ValueError, "No items"):
            q06.run(self.db, self.base, self.csv)
        self.assertFalse(self.csv.exists())
