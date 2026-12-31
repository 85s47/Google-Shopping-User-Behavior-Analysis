"""Step 38 validates candidate scope and keeps later purchases out of predictors."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa

# isort: split
import build_pair_features as pair
import build_user_features as user


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "events.parquet"
        self.report = self.root / "counts.csv"
        self.t = pd.Timestamp("2025-11-28")
        rows = [(h, "9", "7", "2", 1, 1) for h in range(-168, 168)]
        rows.extend(
            [
                (-169, "01", "99", "4", 3, 1),
                (-168, "01", "1", "3", 1, 5),
                (-167, "01", "1", "3", 1, 2),
                (-164, "01", "1", "3", 3, 2),
                (-2, "01", "1", "3", 3, 3),
                (-1, "01", "1", "3", 2, 1),
                (-1, "01", "01", "3", 4, 2),
                (-24, "1", "1", "3", 2, 1),
                (0, "01", "1", "3", 4, 3),
                (4, "01", "1", "3", 4, 2),
                (50, "01", "55", "4", 4, 1),
                (167, "9", "7", "2", 4, 1),
                (168, "1", "1", "3", 4, 1),
                (1, "2", "1", "3", 4, 1),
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
        self.data["time"] = self.t + pd.to_timedelta(self.data.time, unit="h")
        self.data["behavior_count"] = self.data.behavior_count.astype("uint32")
        self.data = self.data.sample(frac=1, random_state=1).reset_index(drop=True)
        self.prepare()

    def prepare(self):
        self.data.to_parquet(self.source, index=False)
        d = self.data.assign(event_date=self.data.time.dt.normalize())
        d["raw_buys"] = d.behavior_count.where(d.behavior_type.eq(4), 0)
        d["buyer"] = d.user_id.where(d.behavior_type.eq(4))
        daily = d.groupby("event_date").agg(
            unique_events=("time", "size"),
            raw_events=("behavior_count", "sum"),
            raw_purchases=("raw_buys", "sum"),
            dau=("user_id", "nunique"),
            buyers=("buyer", "nunique"),
        )
        csv = self.root / "daily.csv"
        daily.to_csv(csv)
        with redirect_stdout(StringIO()):
            user.run(
                self.source,
                csv,
                self.root,
                self.root / "users.csv",
                17,
                ("2025-11-28",),
            )

    def execute(self, size=17):
        with redirect_stdout(StringIO()):
            pair.run(self.source, self.root, self.report, size, ("2025-11-28",))
        x = pd.read_parquet(self.root / pair.X_NAME)
        y = pd.read_parquet(self.root / pair.Y_NAME)
        self.assertTrue(x[pair.KEY].equals(y[pair.KEY]))
        self.assertFalse(x.duplicated(pair.KEY).any())
        self.assertNotIn("buy_next_7d", x)
        return x.set_index(pair.PAIR), y.set_index(pair.PAIR)

    def test_counts(self):
        x, _ = self.execute()
        a = x.loc[("01", "1")]
        self.assertEqual((a.pair_views_7d, a.pair_view_hours_7d), (7, 2))
        self.assertEqual(
            (a.pair_cart_7d, a.pair_carts_7d, a.pair_cart_recency_h), (1, 5, 2)
        )
        self.assertEqual((a.pair_active_days_7d, a.pair_recency_h), (2, 1))
        self.assertEqual((a.pair_favorites_7d, a.pair_bought_7d), (1, 0))
        self.assertTrue(pd.isna(x.loc[("1", "1"), "pair_cart_recency_h"]))

    def test_targets(self):
        x, y = self.execute()
        self.assertEqual(
            set(y.index), {("1", "1"), ("01", "1"), ("01", "01"), ("9", "7")}
        )
        self.assertEqual(x.loc[("01", "01"), "pair_bought_7d"], 1)
        self.assertEqual(
            y.buy_next_7d.to_dict(),
            {("1", "1"): 0, ("01", "1"): 1, ("01", "01"): 0, ("9", "7"): 1},
        )
        row = pd.read_csv(self.report).iloc[0]
        self.assertEqual(
            (row.positive_pairs, row.negative_pairs, row.missed_pairs), (2, 2, 2)
        )
        self.assertEqual((row.positive_pct, row.coverage_pct), (50, 50))

    def test_no_future_purchases(self):
        old, _ = self.execute()
        self.data.loc[self.data.time.ge(self.t), "behavior_type"] = 1
        self.prepare()
        x, y = self.execute()
        pd.testing.assert_frame_equal(old, x)
        self.assertEqual(y.buy_next_7d.sum(), 0)
        self.assertTrue(pd.isna(pd.read_csv(self.report).coverage_pct.iloc[0]))

    def test_batches(self):
        x, y = self.execute(8)
        a, b = self.execute(1000)
        pd.testing.assert_frame_equal(x, a)
        pd.testing.assert_frame_equal(y, b)

    def test_future_row_rejected(self):
        with self.assertRaisesRegex(ValueError, "Outside history"):
            pair.aggregate(pa.Table.from_pandas(self.data), self.t)

    def test_wrong_category(self):
        self.data.loc[
            self.data.time.eq(self.t - pd.Timedelta(hours=100)), "item_category"
        ] = "8"
        mask = self.data.time.between(self.t - user.WEEK, self.t, inclusive="left")
        history = pa.Table.from_pandas(self.data.loc[mask], preserve_index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting categories"):
            pair.aggregate(history, self.t)

    def test_stale_users(self):
        self.execute()
        old = [self.root / pair.X_NAME, self.root / pair.Y_NAME, self.report]
        saved = [p.read_bytes() for p in old]
        ref = self.root / "user_features_7d.parquet"
        d = pd.read_parquet(ref)
        d["user_items_7d"] += 1
        d.to_parquet(ref, index=False)
        with self.assertRaisesRegex(ValueError, "Step 37"):
            self.execute()
        self.assertEqual(saved, [p.read_bytes() for p in old])

    def test_duplicate_cutoff(self):
        with self.assertRaisesRegex(ValueError, "Distinct midnight"):
            pair.run(self.source, self.root, self.report, 100, ("2025-11-28",) * 2)
