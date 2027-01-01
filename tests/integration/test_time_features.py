"""Regression checks for dated hours, cutoff isolation and reconciliation."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_time_features as hourly


class TimeFeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "clean.parquet"
        self.base = self.root / "time_base.parquet"
        self.users = self.root / "user_features_7d.parquet"
        self.report = self.root / "report.csv"
        self.out = self.root / hourly.NAME
        self.cutoff = "2025-11-28"
        t = pd.Timestamp(self.cutoff)
        hours = pd.date_range(t - pd.Timedelta(days=7), periods=168, freq="h")
        rows = [(h, "9", 1, 1) for h in hours]
        # Two distinct purchase keys for 01 in the same hour, on different items.
        rows.extend(
            [
                (hours[0], "01", 1, 2),
                (hours[0], "01", 4, 3),
                (hours[-1], "1", 4, 4),
                (hours[0], "01", 4, 2),
                (t, "9", 4, 900),
                (hours[0] - pd.Timedelta(hours=1), "9", 4, 800),
            ]
        )
        self.data = pd.DataFrame(
            rows, columns=["time", "user_id", "behavior_type", "behavior_count"]
        )
        self.data.to_parquet(self.source, index=False)
        self.ref = pd.DataFrame(
            dict(
                time=hours,
                distinct_buyers=0,
                distinct_users=1,
                raw_events=1,
                raw_purchases=0,
            )
        )
        self.ref.iloc[0, 1:] = [1, 2, 8, 5]
        self.ref.iloc[-1, 1:] = [1, 2, 5, 4]
        self.ref.to_parquet(self.base, index=False)
        pd.DataFrame(
            dict(
                cutoff=t,
                user_id=["9", "1", "01"],
                user_events_7d=[168, 4, 7],
                user_buys_7d=[0, 4, 5],
                user_active_days_7d=[7, 1, 1],
                user_buy_days_7d=[0, 1, 1],
            )
        ).to_parquet(self.users, index=False)

    def build(self, size=1000, dates=None):
        with redirect_stdout(StringIO()):
            hourly.run(
                source=self.source,
                base=self.base,
                local=self.root,
                report=self.report,
                batch_size=size,
                cutoffs=(self.cutoff,) if dates is None else dates,
            )
        return pd.read_parquet(self.out)

    def test_calendar_and_frequency(self):
        out = self.build()
        self.assertEqual(out.columns.tolist(), hourly.KEY + hourly.FEATURES)
        self.assertEqual(len(out), 168)
        self.assertFalse(out.duplicated(hourly.KEY).any())
        self.assertEqual(out.weekday.tolist()[::24], [5, 6, 7, 1, 2, 3, 4])
        self.assertEqual(out.is_weekend.tolist(), [0] * 24 + [1] * 48 + [0] * 96)
        self.assertEqual(out.hour_buyers.tolist(), [1] + [0] * 166 + [1])
        self.assertEqual(out.hour_users.sum(), 170)
        self.assertEqual(out.hour_events.sum(), 179)
        audit = pd.read_csv(self.report)
        self.assertEqual(
            audit.iloc[0].tolist(), [self.cutoff, 168, 48, 3, 170, 2, 179, 9]
        )

    def test_batches(self):
        expected = self.build()
        self.data.sample(frac=1, random_state=4).to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(self.build(1), expected)

    def test_history_only(self):
        expected = self.build()
        self.data.iloc[:-2].to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(self.build(), expected)

    def test_missing_hour(self):
        self.data.drop(index=1).to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "168 complete"):
            self.build()

    def test_not_on_hour(self):
        self.data.loc[1, "time"] += pd.Timedelta(minutes=1)
        self.data.to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "168 complete"):
            self.build()

    def test_invalid_events(self):
        for col, bad in [
            ("behavior_type", 5),
            ("behavior_count", 0),
            ("user_id", None),
        ]:
            with self.subTest(col=col):
                d = self.data.copy()
                d.loc[0, col] = bad
                d.to_parquet(self.source, index=False)
                with self.assertRaisesRegex(ValueError, "Invalid historical"):
                    self.build()

    def test_shifted_hourly_total(self):
        self.build()
        before = [p.read_bytes() for p in (self.out, self.report)]
        self.ref.loc[[0, 1], "raw_events"] = [7, 2]
        self.ref.to_parquet(self.base, index=False)
        with self.assertRaisesRegex(ValueError, "time_base"):
            self.build()
        self.assertEqual(before, [p.read_bytes() for p in (self.out, self.report)])

    def test_stale_user(self):
        d = pd.read_parquet(self.users)
        d.loc[0, "user_active_days_7d"] = 6
        d.to_parquet(self.users, index=False)
        with self.assertRaisesRegex(ValueError, "Step 37"):
            self.build()

    def test_later_window_failure(self):
        with self.assertRaisesRegex(ValueError, "Empty history"):
            self.build(dates=(self.cutoff, "2025-12-19"))
        self.assertFalse(self.out.exists() or self.report.exists())

    def test_settings(self):
        for dates in [(), (self.cutoff, self.cutoff), ("2025-11-28 01:00",)]:
            with self.assertRaisesRegex(ValueError, "midnight"):
                self.build(dates=dates)
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.build(0)


if __name__ == "__main__":
    unittest.main()
