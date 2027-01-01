"""Regression tests for complete item calendars and signed day changes."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_item_date_features as daily


class ItemDateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.local = Path(tmp.name)
        self.source = self.local / "source.parquet"
        self.audit = self.local / "audit.csv"
        self.out = self.local / daily.NAME
        self.items = self.local / daily.item.OUTPUT.name
        self.times = self.local / daily.hourly.NAME
        self.cutoff = "2025-11-28"
        t = pd.Timestamp(self.cutoff)
        h = pd.date_range(t - pd.Timedelta(days=7), periods=168, freq="h")
        rows = [(v, "9", "99", 1, 1) for v in h]
        rows.extend(
            [
                (h[0], "01", "01", 1, 5),
                (h[0], "01", "1", 4, 3),
                (h[1], "01", "1", 4, 1),
                (h[2], "01", "01", 4, 1),
                (h[72], "01", "01", 1, 2),
                (h[73], "01", "01", 4, 2),
                (h[74], "01", "1", 3, 1),
                (h[95], "01", "1", 1, 1),
                (h[-1], "1", "1", 2, 4),
                (t, "01", "1", 1, 300),
                (h[0] - pd.Timedelta(hours=1), "01", "1", 1, 500),
            ]
        )
        self.data = pd.DataFrame(
            rows,
            columns=["time", "item_id", "user_id", "behavior_type", "behavior_count"],
        )
        self.data["behavior_count"] = self.data.behavior_count.astype("uint32")
        self.data.to_parquet(self.source, index=False)
        pd.DataFrame(
            dict(
                cutoff=t,
                item_id=["9", "01", "1"],
                item_users_7d=[1, 2, 1],
                item_buyers_7d=[0, 2, 0],
                item_views_7d=[168, 8, 0],
            )
        ).to_parquet(self.items, index=False)
        ref = pd.DataFrame(dict(cutoff=t, event_hour=h, hour_events=1))
        ref.loc[[0, 1, 2, 72, 73, 74, 95, 167], "hour_events"] = [
            9,
            2,
            2,
            3,
            3,
            2,
            2,
            5,
        ]
        ref.to_parquet(self.times, index=False)

    def build(self, size=1000, dates=None):
        with redirect_stdout(StringIO()):
            daily.run(
                source=self.source,
                local=self.local,
                report=self.audit,
                batch_size=size,
                cutoffs=(self.cutoff,) if dates is None else dates,
            )
        return pd.read_parquet(self.out)

    def test_gaps_and_signed_changes(self):
        d = self.build()
        self.assertEqual(d.columns.tolist(), daily.KEY + daily.FEATURES)
        self.assertEqual(len(d), 21)
        self.assertFalse(d.duplicated(daily.KEY).any())
        a = d[d.item_id == "01"]
        self.assertEqual(a.item_daily_views.tolist(), [5, 0, 0, 3, 0, 0, 0])
        self.assertTrue(pd.isna(a.item_view_change.iloc[0]))
        self.assertEqual(a.item_view_change.iloc[1:].tolist(), [-5, 0, 3, -3, 0, 0])
        self.assertEqual(a.item_daily_buyers.tolist(), [2, 0, 0, 1, 0, 0, 0])
        self.assertEqual(a.item_daily_users.tolist(), [2, 0, 0, 2, 0, 0, 0])
        self.assertEqual(d.item_view_change.isna().sum(), 3)

    def test_favorite_without_view(self):
        d = self.build()
        a = d[d.item_id == "1"]
        self.assertEqual(a.item_daily_users.tolist(), [0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(a.item_daily_views.sum(), 0)
        self.assertEqual(a.item_daily_buyers.sum(), 0)
        self.assertEqual(
            pd.read_csv(self.audit).iloc[0].tolist(),
            [self.cutoff, 3, 21, 10, 11, 176, 3, 12, 3],
        )

    def test_cross_batch_and_order(self):
        expected = self.build()
        self.data.sample(frac=1, random_state=3).to_parquet(
            self.source, index=False, row_group_size=5
        )
        pd.testing.assert_frame_equal(self.build(1), expected)

    def test_cutoff(self):
        expected = self.build()
        self.data.iloc[:-2].to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(self.build(), expected)

    def test_reset_per_window(self):
        self.data.iloc[:-2].to_parquet(self.source, index=False)
        for path, dates in [
            (self.source, ["time"]),
            (self.times, ["cutoff", "event_hour"]),
            (self.items, ["cutoff"]),
        ]:
            a = pd.read_parquet(path)
            b = a.copy()
            for col in dates:
                b[col] += pd.Timedelta(days=7)
            pd.concat([a, b], ignore_index=True).to_parquet(path, index=False)
        d = self.build(dates=(self.cutoff, "2025-12-05"))
        self.assertEqual(len(d), 42)
        self.assertEqual(d.item_view_change.isna().sum(), 6)
        self.assertFalse(d.duplicated(daily.KEY).any())
        self.assertTrue(
            d[d.date.eq(d.cutoff - pd.Timedelta(days=7))].item_view_change.isna().all()
        )

    def test_global_gap(self):
        self.data.drop(index=10).to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "168 complete"):
            self.build()

    def test_invalid_code_or_count(self):
        for col, bad in [("behavior_type", 5), ("behavior_count", 0)]:
            d = self.data.copy()
            d.loc[0, col] = bad
            d.to_parquet(self.source, index=False)
            with self.assertRaisesRegex(ValueError, "Invalid historical"):
                self.build()

    def test_weekly_reference(self):
        ref = pd.read_parquet(self.items)
        ref.loc[1, "item_buyers_7d"] = 3
        ref.to_parquet(self.items, index=False)
        with self.assertRaisesRegex(ValueError, "Step 39"):
            self.build()

    def test_stale_hours_protect_existing_outputs(self):
        self.build()
        before = [p.read_bytes() for p in (self.out, self.audit)]
        ref = pd.read_parquet(self.times)
        ref.loc[[0, 1], "hour_events"] = [8, 3]
        ref.to_parquet(self.times, index=False)
        with self.assertRaisesRegex(ValueError, "Step 42"):
            self.build()
        self.assertEqual(before, [p.read_bytes() for p in (self.out, self.audit)])

    def test_incomplete_second_window(self):
        with self.assertRaises(ValueError):
            self.build(dates=(self.cutoff, "2025-12-19"))
        self.assertFalse(self.out.exists() or self.audit.exists())

    def test_bad_options(self):
        for dates in [(), (self.cutoff, self.cutoff), ("2025-11-28 01:00",)]:
            with self.assertRaisesRegex(ValueError, "midnight"):
                self.build(dates=dates)
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.build(0)


if __name__ == "__main__":
    unittest.main()
