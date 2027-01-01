"""Clock-hour preference, cross-date counting and snapshot checks."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_user_hour_features as uh


class UserHourTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "clean.parquet"
        self.audit = self.root / "audit.csv"
        self.out = self.root / uh.NAME
        self.times = self.root / uh.hourly.NAME
        self.users = self.root / "user_features_7d.parquet"
        self.cutoff = "2025-11-28"
        t = pd.Timestamp(self.cutoff)
        h = pd.date_range(t - pd.Timedelta(days=7), periods=168, freq="h")
        rows = [(v, "9", 1, 1) for v in h]
        rows.extend(
            [
                (h[0], "01", 1, 3),
                (h[0], "01", 4, 2),
                (h[24], "01", 4, 1),
                (h[48], "01", 1, 1),
                (h[23], "01", 4, 2),
                (h[0], "1", 1, 4),
                (h[0], "01", 4, 1),
                (t, "01", 4, 200),
                (h[0] - pd.Timedelta(hours=1), "1", 4, 50),
            ]
        )
        self.data = pd.DataFrame(
            rows, columns=["time", "user_id", "behavior_type", "behavior_count"]
        )
        self.data.to_parquet(self.source, index=False)
        ref = pd.DataFrame(
            dict(
                cutoff=t,
                event_hour=h,
                weekday=h.day_of_week + 1,
                is_weekend=(h.day_of_week >= 5).astype(int),
                hour_users=1,
                hour_buyers=0,
                hour_events=1,
            )
        )
        ref.loc[[0, 23, 24, 48], ["hour_users", "hour_buyers", "hour_events"]] = [
            [3, 1, 11],
            [2, 1, 3],
            [2, 1, 2],
            [2, 0, 2],
        ]
        ref.to_parquet(self.times, index=False)
        pd.DataFrame(
            dict(
                cutoff=t,
                user_id=["01", "1", "9"],
                user_events_7d=[10, 4, 168],
                user_buys_7d=[6, 0, 0],
                user_active_days_7d=[3, 1, 7],
                user_buy_days_7d=[2, 0, 0],
            )
        ).to_parquet(self.users, index=False)

    def build(self, size=500, dates=None):
        with redirect_stdout(StringIO()):
            uh.run(
                source=self.source,
                local=self.root,
                report=self.audit,
                batch_size=size,
                cutoffs=(self.cutoff,) if dates is None else dates,
            )
        return pd.read_parquet(self.out)

    def test_cross_date_and_weight(self):
        d = self.build()
        self.assertEqual(d.columns.tolist(), uh.KEY + uh.FEATURES)
        self.assertFalse(d.duplicated(uh.KEY).any())
        self.assertEqual(len(d), 72)
        x = d.set_index(["user_id", "hour"])
        self.assertEqual(x.loc[("01", 0), uh.FEATURES].tolist(), [0.8, 3, 2])
        self.assertEqual(x.loc[("01", 23), uh.FEATURES].tolist(), [0.2, 1, 1])
        self.assertEqual(x.loc[("1", 0), uh.FEATURES].tolist(), [1, 1, 0])
        self.assertEqual(x.loc[("01", 1), uh.FEATURES].tolist(), [0, 0, 0])
        self.assertEqual(x.loc[("9", 23), uh.FEATURES].tolist(), [1 / 24, 7, 0])
        self.assertEqual(
            pd.read_csv(self.audit).iloc[0].tolist(),
            [self.cutoff, 3, 72, 27, 2, 173, 3, 182],
        )

    def test_clock_grid(self):
        d = self.build()
        for _, group in d.groupby("user_id"):
            self.assertEqual(group.hour.tolist(), list(range(24)))
            self.assertAlmostEqual(group.uh_event_share_7d.sum(), 1)

    def test_cross_batch(self):
        expected = self.build()
        self.data.sample(frac=1, random_state=2).to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(self.build(1), expected)

    def test_cutoff_isolation(self):
        expected = self.build()
        self.data.iloc[:-2].to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(self.build(), expected)

    def test_no_zero_imputation_for_missing_source_hour(self):
        self.data.drop(index=1).to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "168 complete"):
            self.build()

    def test_bad_distribution_same_hour_across_dates(self):
        self.build()
        before = [p.read_bytes() for p in (self.out, self.audit)]
        ref = pd.read_parquet(self.times)
        ref.loc[[0, 24], "hour_events"] = [10, 3]
        ref.to_parquet(self.times, index=False)
        with self.assertRaisesRegex(ValueError, "Step 42"):
            self.build()
        self.assertEqual(before, [p.read_bytes() for p in (self.out, self.audit)])

    def test_stale_users(self):
        d = pd.read_parquet(self.users)
        d.loc[0, "user_events_7d"] = 11
        d.to_parquet(self.users, index=False)
        with self.assertRaisesRegex(ValueError, "Step 37"):
            self.build()

    def test_later_failure(self):
        with self.assertRaisesRegex(ValueError, "Empty history"):
            self.build(dates=(self.cutoff, "2025-12-19"))
        self.assertFalse(self.out.exists() or self.audit.exists())

    def test_invalid_arguments(self):
        for dates in [(), (self.cutoff, self.cutoff), ("2025-12-05 01:00",)]:
            with self.assertRaisesRegex(ValueError, "midnight"):
                self.build(dates=dates)
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.build(size=0)


if __name__ == "__main__":
    unittest.main()
