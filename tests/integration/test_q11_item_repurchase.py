"""Check Q11 day boundaries, denominators, coverage and export safeguards."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q11_item_repurchase as q11


class RepurchaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "fixture.sqlite3"
        self.base = self.folder / "items.parquet"
        start = datetime(2025, 11, 26)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript((q11.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_category VALUES ('9');
                INSERT INTO dim_item VALUES ('07','9'), ('7','9'), ('8','9');
                INSERT INTO dim_user VALUES ('01'), ('1'), ('2'), ('3'), ('4'), ('5');
            """)
            db.executemany(
                "INSERT INTO dim_time VALUES (?, ?)",
                [(500 - h, str(start + timedelta(hours=h))) for h in range(9 * 24)],
            )
            rows = [
                ("01", 0, "07", 4, 3),
                ("01", 23, "07", 4, 1),
                ("01", 24, "7", 4, 1),
                ("01", 25, "07", 1, 12),
                ("1", 0, "07", 4, 1),
                ("1", 8 * 24, "07", 4, 1),
                ("2", 24 + 1, "07", 4, 1),
                ("2", 8 * 24 + 23, "07", 4, 1),
                ("3", 2 * 24, "07", 4, 1),
                ("3", 3 * 24, "07", 4, 1),
                ("4", 23, "7", 4, 1),
                ("4", 24, "7", 4, 1),
                ("4", 48, "7", 4, 1),
                ("4", 2, "07", 4, 1),
                ("4", 26, "07", 4, 1),
                ("5", 4, "8", 1, 2),
            ]
            db.executemany(
                "INSERT INTO fact_user_behavior VALUES (?,?,?,?,?)",
                [(u, 500 - h, i, b, n) for u, h, i, b, n in rows],
            )
        pd.DataFrame(
            {
                "item_id": ["07", "7", "8"],
                "distinct_buyers": [5, 2, 0],
                "unique_purchases": [10, 4, 0],
                "raw_purchases": [12, 4, 0],
            }
        ).to_parquet(self.base, index=False)

    def test_distinct_dates(self):
        data = q11.purchase_pairs(self.db).set_index(["user_id", "item_id"])
        row = data.loc[("01", "07")]
        self.assertEqual(
            (row.raw_purchases, row.purchase_hours, row.repeat_buyer), (4, 2, 0)
        )
        self.assertEqual(data.loc[("4", "7"), "buy_days"], 3)
        self.assertEqual(data.loc[("4", "7"), "repeat_7d"], 1)

    def test_seven_day_boundary_and_censoring(self):
        data = q11.purchase_pairs(self.db).set_index(["user_id", "item_id"])
        self.assertEqual(data.loc[("2", "07"), "repeat_7d"], 1)
        self.assertEqual(data.loc[("1", "07"), "repeat_7d"], 0)
        row = data.loc[("3", "07")]
        self.assertEqual((row.repeat_buyer, row.eligible, row.repeat_7d), (1, 0, 0))

    def test_denominators(self):
        data = q11.purchase_pairs(self.db)
        items = q11.by_item(data)
        q11.check_base(items, self.base)
        summary = q11.summarize(data, items).set_index("metric")
        for name, expected in [
            ("buyers_multiple_dates_any_item", (5, 5)),
            ("buyers_repeat_same_item", (4, 5)),
            ("pairs_multiple_dates", (5, 7)),
            ("pairs_repeat_7d", (3, 6)),
            ("items_with_repeat_buyers", (2, 2)),
        ]:
            self.assertEqual(
                tuple(summary.loc[name, ["numerator", "denominator"]]), expected
            )

    def test_no_eligible_pairs(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM dim_time WHERE time_id = ?", (500 - 4 * 24,))
        data = q11.purchase_pairs(self.db)
        items = q11.by_item(data)
        self.assertTrue(items.repeat_7d_pct.isna().all())
        summary = q11.summarize(data, items).set_index("metric")
        self.assertTrue(pd.isna(summary.loc["pairs_repeat_7d", "pct"]))

    def test_invalid_reference_preserves_previous_output(self):
        ref = pd.read_parquet(self.base)
        ref.loc[0, "distinct_buyers"] = 4
        ref.to_parquet(self.base, index=False)
        report = self.folder / "q11_item_repurchase.csv"
        report.write_text("old")
        with self.assertRaisesRegex(ValueError, "item_base"):
            q11.run(self.db, self.base, self.folder)
        self.assertEqual(report.read_text(), "old")

    def test_no_purchases(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE behavior_type = 4")
        with self.assertRaisesRegex(ValueError, "No purchases"):
            q11.purchase_pairs(self.db)

    def test_export(self):
        from unittest.mock import patch

        with patch.object(q11, "MIN_BUYERS", 5):
            q11.run(self.db, self.base, self.folder)
        board = pd.read_csv(
            self.folder / "q11_item_repurchase_by_item.csv", dtype={"item_id": str}
        )
        self.assertEqual(board.item_id.tolist(), ["07"])
        self.assertNotIn("user_id", board)
        self.assertEqual(board.repeat_pct.iloc[0], 80.0)
