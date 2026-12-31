"""Boundary checks for the two Q10 rule-based segmentations."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q10_user_segments as q10


class SegmentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "test.sqlite3"
        self.ref = Path(tmp.name) / "ref.parquet"
        self.out = Path(tmp.name) / "out.csv"
        # User, raw events, days since last view, purchases by days before cutoff.
        fixtures = [
            ("01", 19, 0, {0: 1, 1: 1}),
            ("1", 20, 0, {}),
            ("2", 50, 0, {0: 1, 1: 1}),
            ("3", 80, 0, {0: 20}),
            ("4", 100, 0, {1: 1, 2: 1}),
            ("5", 100, 7, {}),
            ("6", 120, 13, {13: 1, 14: 1}),
            ("7", 150, 0, {d: 1 for d in range(7, 12)}),
            ("8", 180, 6, {d: 1 for d in range(6, 11)}),
            ("9", 200, 14, {}),
        ]
        end = datetime(2025, 12, 18, 10)
        rows = []
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript((q10.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_category VALUES ('6');
                INSERT INTO dim_item VALUES ('9','6');
            """)
            db.executemany(
                "INSERT INTO dim_time VALUES (?,?)",
                [(i, str(end - timedelta(days=i))) for i in range(15)],
            )
            for user, total, gap, buys in fixtures:
                db.execute("INSERT INTO dim_user VALUES (?)", (user,))
                db.execute(
                    "INSERT INTO fact_user_behavior VALUES (?,?,'9',1,?)",
                    (user, gap, total - sum(buys.values())),
                )
                db.executemany(
                    "INSERT INTO fact_user_behavior VALUES (?,?,'9',4,?)",
                    [(user, d, n) for d, n in buys.items()],
                )
                rows.append(
                    [
                        user,
                        end - timedelta(days=gap),
                        total,
                        len(buys) + 1,
                        sum(buys.values()),
                        len(set(buys) | {gap}),
                    ]
                )
        self.reference = pd.DataFrame(rows, columns=["user_id", "last_hour", *q10.CORE])
        self.reference.to_parquet(self.ref, index=False)

    def test_thresholds_and_text_ids(self):
        data = q10.profiles(self.db).set_index("user_id")
        labels = data.behavior_segment
        self.assertEqual(labels["01"], "small_sample")
        self.assertEqual(labels["1"], "lower_no_buy")
        self.assertEqual(labels["2"], "lower_high_share")
        self.assertEqual(labels["3"], "lower_other_buy")
        self.assertEqual(labels["4"], "higher_high_share")
        self.assertEqual(labels["5"], "higher_no_buy")
        self.assertEqual(labels["6"], "higher_other_buy")
        self.assertEqual(data.loc["3", "buy_days"], 1)
        self.assertTrue(pd.isna(data.loc["9", "since_buy_days"]))

    def test_even_median_without_ties(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute(
                "UPDATE fact_user_behavior SET behavior_count=101 " "WHERE user_id='5'"
            )
        self.assertTrue(q10.profiles(self.db).median_events.eq(100.5).all())

    def test_recency_and_frequency(self):
        labels = q10.profiles(self.db).set_index("user_id").activity_segment
        self.assertEqual(labels["5"], "inactive_7_13")
        self.assertEqual(labels["6"], "inactive_7_13")
        self.assertEqual(labels["7"], "recent_other")
        self.assertEqual(labels["8"], "recent_frequent")
        self.assertEqual(labels["9"], "inactive_14plus")

    def test_two_independent_panels(self):
        q10.run(self.db, self.ref, self.out)
        df = pd.read_csv(self.out)
        self.assertNotIn("user_id", df)
        self.assertEqual(set(df.panel), set(q10.LABELS))
        for _, panel in df.groupby("panel"):
            self.assertEqual(panel.users.sum(), 10)
            self.assertEqual(panel.buyers.sum(), 7)
            self.assertEqual(panel.raw_events.sum(), self.reference.raw_events.sum())
            self.assertEqual(
                panel.raw_purchases.sum(), self.reference.raw_purchases.sum()
            )

    def test_share_sensitivity(self):
        data = pd.DataFrame(
            {
                "raw_events": [200, 200, 200, 200, 400, 10],
                "median_events": [400] * 6,
                "buy_days": [2, 2, 2, 1, 3, 2],
                "raw_purchases": [3, 4, 5, 10, 40, 2],
            }
        )
        self.assertEqual(q10.sensitivity(data), {1.5: 3, 2.0: 2, 2.5: 1})

    def test_stale_base(self):
        self.reference.loc[0, "raw_events"] += 1
        self.reference.to_parquet(self.ref, index=False)
        self.out.write_text("old")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            q10.run(self.db, self.ref, self.out)
        self.assertEqual(self.out.read_text(), "old")

    def test_empty(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM fact_user_behavior")
        with self.assertRaisesRegex(ValueError, "one record"):
            q10.profiles(self.db)
