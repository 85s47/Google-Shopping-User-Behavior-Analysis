"""Integration tests for elapsed time, distinct people, ties and validation."""

import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q12_category_conversion as q12


class CategoryConversionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "data.sqlite3"
        self.base = Path(tmp.name) / "base.parquet"
        self.out = Path(tmp.name) / "out.csv"
        start = datetime(2025, 11, 28)
        # End hour 180. Hour 12 is the final eligible anchor.
        rows = [
            ("01", 0, "1", 1, 5),
            ("01", 0, "1", 4, 1),
            ("01", 168, "2", 4, 3),
            ("1", 0, "1", 1, 1),
            ("1", 0, "2", 4, 1),
            ("1", 169, "1", 4, 2),
            ("2", 1, "2", 4, 1),
            ("2", 2, "1", 1, 1),
            ("2", 3, "2", 1, 1),
            ("2", 171, "1", 4, 1),
            ("2", 4, "3", 4, 1),
            ("3", 12, "1", 1, 1),
            ("3", 180, "1", 4, 1),
            ("4", 13, "2", 1, 1),
            ("4", 14, "2", 4, 1),
            ("5", 1, "4", 3, 1),
            ("5", 4, "5", 1, 1),
        ]
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript((q12.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
            INSERT INTO dim_category VALUES ('01'),('1'),('2'),('3');
            INSERT INTO dim_item VALUES ('1','01'),('2','01'),
                ('3','1'),('4','2'),('5','3');
            INSERT INTO dim_user VALUES ('01'),('1'),('2'),('3'),('4'),('5');
            """)
            db.executemany(
                "INSERT INTO dim_time VALUES (?,?)",
                [(200 - h, str(start + timedelta(hours=h))) for h in range(181)],
            )
            db.executemany(
                "INSERT INTO fact_user_behavior VALUES (?,?,?,?,?)",
                [(u, 200 - h, i, b, n) for u, h, i, b, n in rows],
            )
        self.ref = pd.DataFrame(
            {
                "item_category": ["01", "1", "2", "3"],
                "distinct_users": [5, 1, 1, 1],
                "distinct_buyers": [5, 1, 0, 0],
                "raw_views": [10, 0, 0, 1],
                "raw_purchases": [11, 1, 0, 0],
            }
        )
        self.ref.to_parquet(self.base, index=False)

    def test_distinct_category_window(self):
        row = q12.category_conversion(self.db).set_index("item_category").loc["01"]
        self.assertEqual((row.viewers, row.eligible, row.excluded), (5, 4, 1))
        self.assertEqual((row.strict, row.tie_only, row.unmatched), (2, 1, 1))
        self.assertEqual((row.strict_pct, row.incl_ties_pct), (50, 75))

    def test_same_category_different_item(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE user_id <> '01'")
        row = q12.category_conversion(self.db).iloc[0]
        self.assertEqual((row.strict, row.tie_only, row.raw_purchases), (1, 0, 4))

    def test_anchor_not_reset(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE user_id <> '2'")
        row = q12.category_conversion(self.db).set_index("item_category").loc["01"]
        self.assertEqual((row.strict, row.tie_only, row.unmatched), (0, 0, 1))

    def test_missing_denominator(self):
        data = q12.category_conversion(self.db).set_index("item_category")
        self.assertTrue(data.loc[["1", "2"], "strict_pct"].isna().all())
        self.assertEqual(data.loc["3", "strict_pct"], 0)

    def test_incomplete_calendar(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM dim_time WHERE time_id = 120")
        with self.assertRaisesRegex(ValueError, "Missing hours"):
            q12.category_conversion(self.db)

    def test_display_cutoff_does_not_filter_export(self):
        data = q12.category_conversion(self.db)
        self.assertEqual(q12.ranking(data, 4).item_category.tolist(), ["01"])
        self.assertTrue(q12.ranking(data).empty)
        with redirect_stdout(StringIO()):
            q12.run(self.db, self.base, self.out)
        result = pd.read_csv(self.out, dtype={"item_category": str})
        self.assertEqual(set(result.item_category), {"01", "1", "2", "3"})
        self.assertNotIn("user_id", result)

    def test_mismatch_preserves_previous_csv(self):
        self.out.write_text("previous")
        self.ref.loc[0, "raw_purchases"] = 12
        self.ref.to_parquet(self.base, index=False)
        with (
            self.assertRaisesRegex(ValueError, "category_base"),
            redirect_stdout(StringIO()),
        ):
            q12.run(self.db, self.base, self.out)
        self.assertEqual(self.out.read_text(), "previous")
