"""Q09: same-item paths, tied hours, repeat events and follow-up limits."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q09_purchase_funnel as q09


class FunnelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "test.sqlite3"
        self.csv = Path(tmp.name) / "test.csv"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript((q09.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_user VALUES ('01'),('1'),('9');
                INSERT INTO dim_category VALUES ('2');
                INSERT INTO dim_item VALUES ('7','2'),('8','2'),('9','2');
            """)
            # 181 observed hours. The last eligible starting hour is 12.
            for h in range(181):
                stamp = str(datetime(2025, 11, 26) + timedelta(hours=h))
                db.execute("INSERT INTO dim_time VALUES (?,?)", (500 - h, stamp))
                db.execute(
                    "INSERT INTO fact_user_behavior VALUES ('9',?,'9',4,1)", (500 - h,)
                )

    def add(self, events, user="01", item="7"):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executemany(
                "INSERT INTO fact_user_behavior VALUES (?,?,?,?,?)",
                [(user, 500 - h, item, code, 3) for h, code in events],
            )

    def result(self):
        return q09.funnel(self.db).set_index("path")

    def test_same_person_and_product(self):
        self.add([(0, 1), (1, 1)])
        self.add([(2, 4)], user="1")
        self.add([(3, 4)], item="8")
        row = self.result().loc["14"]
        self.assertEqual(
            (row.eligible_pairs, row.strict_pairs, row.tie_only_pairs), (1, 0, 0)
        )

    def test_tie_only_and_later_success(self):
        self.add([(0, 1), (0, 3), (0, 4)])
        self.add([(0, 1), (0, 3), (0, 4), (1, 3), (2, 4), (3, 4)], item="8")
        df = self.result()
        for code in ["13", "14", "34", "134"]:
            row = df.loc[code]
            self.assertEqual((row.strict_pairs, row.tie_only_pairs), (1, 1))
        self.assertEqual(df.loc["134", "step_pct"], 100)
        self.assertEqual(df.loc["134", "strict_pct"], 50)

    def test_window_end_and_late_start(self):
        self.add([(12, 1), (180, 4)])
        self.add([(13, 1), (14, 4)], item="8")
        self.add([(0, 1), (50, 1), (169, 4)], user="1")
        row = self.result().loc["14"]
        self.assertEqual(
            (row.all_pairs, row.excluded_pairs, row.strict_pairs), (3, 1, 1)
        )
        self.assertEqual(row.strict_pct, 50)

    def test_repeated_action_and_both_orders(self):
        self.add([(0, 3), (1, 1), (2, 2), (3, 3), (4, 2), (5, 4)])
        df = self.result()
        self.assertEqual(df.loc["1234", "strict_pairs"], 1)
        self.assertEqual(df.loc["1324", "strict_pairs"], 1)

    def test_deadline_does_not_reset(self):
        self.add([(0, 1), (10, 3), (170, 4)])
        df = self.result()
        self.assertEqual(df.loc["34", "strict_pairs"], 1)
        self.assertEqual(df.loc["134", "strict_pairs"], 0)
        self.assertTrue(pd.isna(df.loc["24", "strict_pct"]))
        self.assertTrue(pd.isna(df.loc["124", "step_pct"]))

    def test_missing_hour_preserves_previous_file(self):
        self.add([(0, 1)])
        self.csv.write_text("previous")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior WHERE time_id=490")
        with self.assertRaisesRegex(ValueError, "Missing hours"):
            q09.run(self.db, self.csv)
        self.assertEqual(self.csv.read_text(), "previous")

    def test_aggregate_export_and_no_database_changes(self):
        self.add([(0, 1), (1, 4)])
        previous = self.db.read_bytes()
        q09.run(self.db, self.csv)
        self.assertEqual(previous, self.db.read_bytes())
        data = pd.read_csv(self.csv)
        self.assertEqual(len(data), 13)
        self.assertFalse(set(data) & {"user_id", "item_id", "time_id"})
