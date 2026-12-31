"""Exercise historical aggregates and user labels across tiny Parquet batches."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa

# isort: split
import build_user_features as u


class UserFeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "daily.csv"
        self.source = self.root / "data.parquet"
        self.report = self.root / "audit.csv"
        self.t = pd.Timestamp("2025-11-28")
        self.begin = self.t - u.WEEK
        self.times = pd.date_range(self.begin, periods=336, freq="h")
        rows = [(dt, "9", "5", "1", 1, 1) for dt in self.times]
        rows.extend(
            [
                (self.begin, "01", "01", "2", 3, 3),
                (self.begin + pd.Timedelta(hours=1), "01", "01", "2", 3, 2),
                (self.t - pd.Timedelta(hours=1), "01", "1", "2", 4, 5),
                (self.t - pd.Timedelta(hours=2), "01", "01", "2", 4, 1),
                (self.begin, "1", "5", "1", 1, 1),
                (self.t, "01", "7", "3", 4, 9),
                (self.t, "2", "9", "3", 4, 1),
                (self.t + u.WEEK, "1", "5", "1", 4, 2),
                (self.begin - pd.Timedelta(hours=1), "1", "5", "1", 4, 1),
            ]
        )
        self.data = pd.DataFrame(
            rows,
            columns=[
                "time",
                "user_id",
                "item_id",
                "item_category",
                "behavior_type",
                "behavior_count",
            ],
        )
        self.data["behavior_count"] = self.data.behavior_count.astype("uint32")
        self.write_data()

    def write_data(self):
        self.data.to_parquet(self.source, index=False)
        g = self.data.assign(event_date=self.data.time.dt.normalize())
        g["raw_purchases"] = g.behavior_count.where(g.behavior_type.eq(4), 0)
        g["buyer"] = g.user_id.where(g.behavior_type.eq(4))
        daily = g.groupby("event_date").agg(
            unique_events=("time", "size"),
            raw_events=("behavior_count", "sum"),
            raw_purchases=("raw_purchases", "sum"),
            dau=("user_id", "nunique"),
            buyers=("buyer", "nunique"),
        )
        daily.to_csv(self.csv)

    def execute(self, batch_size=17):
        with redirect_stdout(StringIO()):
            u.run(
                self.source,
                self.csv,
                self.root,
                self.report,
                batch_size,
                ("2025-11-28",),
            )
        x = pd.read_parquet(self.root / "user_features_7d.parquet")
        y = pd.read_parquet(self.root / "user_labels_7d.parquet")
        return x.set_index("user_id"), y.set_index("user_id")

    def test_distinct_and_weighted(self):
        x, y = self.execute()
        a = x.loc["01"]
        self.assertEqual((a.user_events_7d, a.user_buys_7d), (11, 6))
        self.assertAlmostEqual(a.user_buy_share_7d, 6 / 11)
        self.assertEqual(
            (a.user_items_7d, a.user_cats_7d, a.user_cart_items_7d), (2, 1, 1)
        )
        self.assertEqual((a.user_active_days_7d, a.user_buy_days_7d), (2, 1))
        self.assertEqual(x.loc["9", "user_buy_days_7d"], 0)
        self.assertTrue(x.index.equals(y.index))

    def test_cutoff_and_end_exclusion(self):
        x, y = self.execute()
        self.assertEqual(set(x.index), {"9", "1", "01"})
        self.assertEqual(x.loc["1", "user_recency_h"], 168)
        self.assertEqual(x.loc["01", "user_recency_h"], 1)
        self.assertEqual(y.loc["01", "user_buy_next_7d"], 1)
        self.assertEqual(y.loc["1", "user_buy_next_7d"], 0)
        self.assertNotIn("user_buy_next_7d", x.columns)
        self.assertNotIn("user_id", pd.read_csv(self.report).columns)

    def test_batch_invariance(self):
        a, b = self.execute(23)
        x, y = self.execute(1000)
        pd.testing.assert_frame_equal(a, x)
        pd.testing.assert_frame_equal(b, y)

    def test_future_change(self):
        a, b = self.execute()
        self.data.loc[self.data.time.eq(self.t), "behavior_type"] = 1
        self.write_data()
        x, y = self.execute()
        pd.testing.assert_frame_equal(a, x)
        self.assertFalse(b.equals(y))

    def test_gap(self):
        self.data = self.data.loc[self.data.time.ne(self.times[7])]
        self.write_data()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.execute()

    def test_reject_future_input(self):
        with self.assertRaisesRegex(ValueError, "History crosses"):
            u.aggregate(pa.Table.from_pandas(self.data), self.t)

    def test_stale_q02(self):
        self.execute()
        old = self.report.read_bytes()
        daily = pd.read_csv(self.csv)
        daily["dau"] += 1
        daily.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "Q02 count mismatch"):
            self.execute()
        self.assertEqual(old, self.report.read_bytes())
