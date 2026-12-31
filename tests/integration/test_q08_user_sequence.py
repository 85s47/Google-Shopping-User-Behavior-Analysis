"""Checks for tied actions, per-user boundaries and gaps in Q08."""

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import q08_user_sequence as q08


class SequenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "fixture.sqlite3"
        self.ref = Path(tmp.name) / "time_base.parquet"
        self.output = Path(tmp.name) / "summary.csv"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript((q08.ROOT / "sql/shopping_schema.sql").read_text())
            db.executescript("""
                INSERT INTO dim_user VALUES ('01'),('1');
                INSERT INTO dim_category VALUES ('9');
                INSERT INTO dim_item VALUES ('7','9'),('8','9');
                INSERT INTO dim_time VALUES
                    (9,'2025-12-01 23:00:00'),(2,'2025-12-02 00:00:00'),
                    (3,'2025-12-02 06:00:00'),(1,'2025-12-02 13:00:00'),
                    (5,'2025-12-03 13:00:00'),(4,'2025-12-04 14:00:00');
                INSERT INTO fact_user_behavior VALUES
                    ('01',9,'7',3,2),('01',9,'8',1,3),('1',9,'8',2,1),
                    ('01',2,'7',1,1),('01',3,'8',4,2),('01',1,'7',1,1),
                    ('01',5,'8',3,1),('01',4,'8',1,1);
            """)
        pd.DataFrame(
            {
                "distinct_users": [2, 1, 1, 1, 1, 1],
                "distinct_buyers": [0, 0, 1, 0, 0, 0],
                "unique_events": [3, 1, 1, 1, 1, 1],
                "raw_events": [6, 1, 2, 1, 1, 1],
            }
        ).to_parquet(self.ref, index=False)

    def test_ties_and_calendar_order(self):
        d = q08.sequence_for_user("01", self.db)
        self.assertEqual(d.step_no.tolist(), list(range(1, 7)))
        self.assertEqual(d.state.iloc[0], "view+cart")
        self.assertEqual(d.raw_events.iloc[0], 5)
        self.assertEqual(d.next_state.iloc[0], "view")
        self.assertTrue(pd.isna(d.prev_hour.iloc[0]))
        self.assertTrue(pd.isna(d.next_hour.iloc[-1]))
        self.assertEqual(d.next_gap_h.dropna().tolist(), [1, 6, 7, 24, 25])
        self.assertEqual(d.prev_gap_h.dropna().tolist(), [1, 6, 7, 24, 25])

    def test_singleton_and_text_ids(self):
        d = q08.sequence_for_user("1", self.db)
        self.assertEqual(d.state.tolist(), ["favorite"])
        self.assertTrue(pd.isna(d.next_state.iloc[0]))
        self.assertTrue(q08.sequence_for_user("999", self.db).empty)
        with self.assertRaises(ValueError):
            q08.sequence_for_user("", self.db)

    def test_gap_bands_and_no_user_rows(self):
        q08.run(self.db, self.ref, self.output)
        d = pd.read_csv(self.output)
        self.assertEqual(list(d), ["state", "next_state", "gap_band", "user_hours"])
        self.assertEqual(
            d.groupby("gap_band").user_hours.sum().to_dict(),
            {"1h": 1, "2-6h": 1, "7-24h": 2, ">24h": 1, "END": 2},
        )

    def test_terminal_not_a_negative(self):
        profile = q08.next_purchase(q08.summarize(self.db, self.ref))
        self.assertEqual(profile.loc["view", "pairs"], 2)
        self.assertEqual(profile.loc["view", "next_buy_pct"], 50)
        self.assertNotIn("favorite", profile.index)

    def test_no_transitions(self):
        d = pd.DataFrame(
            [["view", "END", "END", 1]],
            columns=["state", "next_state", "gap_band", "user_hours"],
        )
        self.assertTrue(q08.next_purchase(d).empty)

    def test_stale_reference_protects_output(self):
        self.output.write_text("previous")
        d = pd.read_parquet(self.ref)
        d.loc[0, "distinct_users"] = 1
        d.to_parquet(self.ref, index=False)
        with self.assertRaisesRegex(ValueError, "time_base mismatch"):
            q08.run(self.db, self.ref, self.output)
        self.assertEqual(self.output.read_text(), "previous")
