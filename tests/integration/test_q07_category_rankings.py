"""Q07 integration tests for cross-item deduplication and ranking rules."""

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q07_category_rankings as q07


class CategoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "categories.sqlite3"
        self.csv = Path(tmp.name) / "result.csv"
        self.base = Path(tmp.name) / "ref.parquet"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript((q07.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_user VALUES ('01'), ('1'), ('2');
                INSERT INTO dim_category VALUES ('07'), ('7'), ('8'), ('9');
                INSERT INTO dim_item VALUES
                    ('1','07'), ('2','07'), ('3','7'), ('4','8'), ('5','9');
                INSERT INTO dim_time VALUES
                    (1,'2025-12-01 02:00:00'), (2,'2025-12-02 02:00:00');
                INSERT INTO fact_user_behavior VALUES
                    ('01',1,'1',1,2), ('01',2,'2',1,3),
                    ('01',1,'1',4,1), ('01',2,'2',4,2),
                    ('1',2,'2',2,1), ('01',1,'3',1,5),
                    ('01',2,'4',1,1), ('2',1,'4',1,1),
                    ('01',1,'5',4,1), ('1',2,'5',4,1);
            """)
        self.ref = pd.DataFrame(
            [
                ["07", 2, 2, 1, 5, 3],
                ["7", 1, 1, 0, 5, 0],
                ["8", 1, 2, 0, 2, 0],
                ["9", 1, 2, 2, 0, 2],
            ],
            columns=[
                "item_category",
                "distinct_items",
                "distinct_users",
                "distinct_buyers",
                "raw_views",
                "raw_purchases",
            ],
        )
        self.ref.to_parquet(self.base, index=False)

    def test_same_user_many_items(self):
        q07.run(self.db, self.base, self.csv)
        result = pd.read_csv(self.csv, dtype={"item_category": str})
        views = result[result.metric.eq("viewers")]
        buys = result[result.metric.eq("buyers")]
        self.assertEqual(views.item_category.tolist(), ["8", "07", "7"])
        self.assertEqual(buys.item_category.tolist(), ["9", "07"])
        self.assertEqual(views.viewers.tolist(), [2, 1, 1])
        self.assertEqual(buys.buyers.tolist(), [2, 1])
        self.assertEqual(buys.raw_purchases.tolist(), [2, 3])
        self.assertTrue(pd.isna(buys.iloc[0].viewer_rank))
        self.assertNotIn("user_id", result)

    def test_cutoff_and_ties(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT INTO fact_user_behavior VALUES ('01',2,'3',1,1)")
        data = q07.category_stats(self.db)
        result = q07.rankings(data, 2)
        self.assertEqual(result.item_category.tolist(), ["8", "7", "9", "07"])
        self.assertEqual(result.iloc[-1].viewer_rank, 3)
        with self.assertRaises(ValueError):
            q07.rankings(data, 0)

    def test_no_buyers(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE behavior_type=4")
        result = q07.rankings(q07.category_stats(self.db))
        self.assertEqual(set(result.metric), {"viewers"})
        self.assertTrue(result.buyer_rank.isna().all())

    def test_stale_base_keeps_existing_report(self):
        self.csv.write_text("old")
        self.ref.loc[0, "distinct_buyers"] = 2
        self.ref.to_parquet(self.base, index=False)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            q07.run(self.db, self.base, self.csv)
        self.assertEqual(self.csv.read_text(), "old")

    def test_empty(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior")
        with self.assertRaisesRegex(ValueError, "Empty"):
            q07.category_stats(self.db)
