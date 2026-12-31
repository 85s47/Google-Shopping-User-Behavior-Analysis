"""Check Step 39 with hand-counted histories and a separate Step 38 reference."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_item_features as item


class ItemTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "history.parquet"
        self.reference = root / "pairs.parquet"
        self.output = root / "items.parquet"
        self.audit = root / "audit.csv"
        self.t = pd.Timestamp("2025-11-28")
        rows = [(n, "9", "8", "5", 1, 1) for n in range(-168, 0)]
        rows.extend(
            [
                (-169, "11", "01", "7", 4, 4),
                (0, "10", "01", "7", 4, 8),
                (-168, "1", "01", "7", 4, 3),
                (-1, "1", "01", "7", 4, 1),
                (-5, "01", "01", "7", 4, 2),
                (-7, "01", "01", "7", 4, 1),
                (-20, "01", "01", "7", 3, 4),
                (-6, "01", "01", "7", 3, 2),
                (-12, "02", "01", "7", 1, 7),
                (-13, "02", "01", "7", 1, 3),
                (-1, "1", "1", "7", 4, 4),
                (-167, "1", "1", "7", 1, 1),
                (-3, "9", "2", "6", 2, 1),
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
        self.data.to_parquet(self.source, index=False, row_group_size=13)
        self.ref = pd.DataFrame(
            [
                ("8", "9", "5", 168, 0, 0),
                ("01", "1", "7", 0, 0, 1),
                ("01", "01", "7", 0, 1, 1),
                ("01", "02", "7", 10, 0, 0),
                ("1", "1", "7", 1, 0, 1),
                ("2", "9", "6", 0, 0, 0),
            ],
            columns=item.REF_COLS,
        )
        self.ref["cutoff"] = self.t
        self.ref.to_parquet(self.reference, index=False)

    def execute(self, size=3):
        with redirect_stdout(StringIO()):
            item.run(
                self.source,
                self.reference,
                self.output,
                self.audit,
                size,
                ("2025-11-28",),
            )
        return pd.read_parquet(self.output).set_index("item_id")

    def test_distinct_and_raw(self):
        x = self.execute()
        self.assertTrue(x.index.is_unique)
        self.assertEqual(set(x.index), {"8", "01", "1", "2"})
        r = x.loc["01"]
        self.assertEqual((r.item_views_7d, r.item_users_7d), (10, 3))
        self.assertEqual((r.item_buyers_7d, r.item_cart_users_7d), (2, 1))
        self.assertAlmostEqual(r.item_buyer_share_7d, 2 / 3)
        self.assertEqual(r.item_repeat_share_7d, 0.5)

    def test_zero_versus_missing(self):
        x = self.execute()
        self.assertEqual(x.loc["1", "item_repeat_share_7d"], 0)
        self.assertEqual(x.loc["2", "item_buyer_share_7d"], 0)
        self.assertTrue(pd.isna(x.loc["2", "item_repeat_share_7d"]))
        self.assertTrue(pd.isna(x.loc["8", "item_repeat_share_7d"]))

    def test_boundary_and_future(self):
        x = self.execute()
        mask = (self.data.time >= self.t) | (
            self.data.time < self.t - pd.Timedelta(days=7)
        )
        self.data.loc[mask, "item_id"] = "9999"
        self.data.to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(x, self.execute())

    def test_batch_invariance(self):
        pd.testing.assert_frame_equal(self.execute(1), self.execute(1000))

    def test_no_expansion(self):
        x = self.execute().reset_index()
        joined = self.ref.merge(x, on=item.KEY, how="left", validate="many_to_one")
        self.assertEqual(len(joined), 6)
        self.assertTrue(joined.item_users_7d.notna().all())
        counts = pd.read_csv(self.audit)
        self.assertNotIn("user_id", counts.columns)
        self.assertEqual(counts.repeat_pairs.iloc[0], 1)

    def test_stale_pair(self):
        self.execute()
        saved = [p.read_bytes() for p in (self.output, self.audit)]
        self.ref.loc[0, "pair_views_7d"] = 167
        self.ref.to_parquet(self.reference, index=False)
        with self.assertRaisesRegex(ValueError, "Step 38"):
            self.execute()
        self.assertEqual(saved, [p.read_bytes() for p in (self.output, self.audit)])

    def test_missing_hour(self):
        self.data[self.data.time.ne(self.t - pd.Timedelta(hours=100))].to_parquet(
            self.source, index=False
        )
        with self.assertRaisesRegex(ValueError, "Missing hours"):
            self.execute()

    def test_category_conflict(self):
        self.data.loc[self.data.user_id.eq("02"), "item_category"] = "4"
        self.data.to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting categories"):
            self.execute()

    def test_duplicate_window(self):
        with self.assertRaisesRegex(ValueError, "distinct midnight"):
            item.run(
                self.source,
                self.reference,
                self.output,
                self.audit,
                3,
                ("2025-11-28",) * 2,
            )
