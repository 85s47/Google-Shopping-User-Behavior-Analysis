"""User-category boundaries, deduplication and reference reconciliation."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_user_category_features as uc


class UserCategoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "clean.parquet"
        self.audit = self.root / "audit.csv"
        self.out = self.root / uc.NAME
        self.t = pd.Timestamp("2025-11-28")
        rows = [(h, "9", "99", "9", 1, 1) for h in range(-168, 0)]
        rows.extend(
            [
                (-169, "01", "20", "07", 4, 10),
                (0, "01", "20", "07", 4, 10),
                (-168, "01", "20", "07", 1, 3),
                (-50, "01", "10", "7", 3, 5),
                (-49, "01", "10", "7", 3, 2),
                (-29, "01", "10", "7", 4, 1),
                (-3, "01", "10", "7", 4, 2),
                (-1, "01", "11", "7", 4, 1),
                (-2, "1", "10", "7", 1, 2),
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
        self.data.sample(frac=1, random_state=1).to_parquet(
            self.source, index=False, row_group_size=7
        )
        self.save(
            "user_features_7d.parquet",
            [
                "user_id",
                "user_events_7d",
                "user_cats_7d",
                "user_items_7d",
                "user_cart_items_7d",
                "user_recency_h",
            ],
            [("01", 14, 2, 3, 1, 1), ("1", 2, 1, 1, 0, 2), ("9", 168, 1, 1, 0, 1)],
        )
        self.save(
            uc.pair.X_NAME,
            [
                "user_id",
                "item_id",
                "item_category",
                "pair_cart_7d",
                "pair_bought_7d",
                "pair_recency_h",
            ],
            [
                ("01", "10", "7", 1, 1, 3),
                ("01", "11", "7", 0, 1, 1),
                ("01", "20", "07", 0, 0, 168),
                ("1", "10", "7", 0, 0, 2),
                ("9", "99", "9", 0, 0, 1),
            ],
        )
        self.save(
            uc.item.OUTPUT.name,
            ["item_id", "item_category"],
            [("10", "7"), ("11", "7"), ("20", "07"), ("99", "9")],
        )
        self.save(
            uc.cat.NAME,
            [
                "item_category",
                "cat_events_7d",
                "cat_users_7d",
                "cat_buyers_7d",
                "cat_item_count_7d",
            ],
            [("7", 13, 2, 1, 2), ("07", 3, 1, 0, 1), ("9", 168, 1, 0, 1)],
        )

    def save(self, name, cols, rows):
        f = pd.DataFrame(rows, columns=cols)
        f["cutoff"] = self.t
        f.to_parquet(self.root / name, index=False)

    def execute(self, size=2):
        with redirect_stdout(StringIO()):
            uc.run(self.source, self.root, self.audit, size, ("2025-11-28",))
        return pd.read_parquet(self.out)

    def test_weighted_share(self):
        x = self.execute().set_index(uc.IDS)
        self.assertAlmostEqual(x.loc[("01", "7"), "uc_event_share_7d"], 11 / 14)
        self.assertAlmostEqual(x.loc[("01", "07"), "uc_event_share_7d"], 3 / 14)
        self.assertEqual(x.loc[("1", "7"), "uc_event_share_7d"], 1)
        self.assertTrue(
            x.groupby(level=0).uc_event_share_7d.sum().sub(1).abs().lt(1e-12).all()
        )

    def test_distinct_items_and_days(self):
        x = self.execute().set_index(uc.IDS)
        a = x.loc[("01", "7")]
        self.assertEqual(
            (a.uc_items_7d, a.uc_cart_items_7d, a.uc_buy_days_7d), (2, 1, 2)
        )
        self.assertEqual(a.uc_recency_h, 1)
        b = x.loc[("01", "07")]
        self.assertEqual((b.uc_recency_h, b.uc_buy_days_7d), (168, 0))

    def test_batch_invariance(self):
        pd.testing.assert_frame_equal(self.execute(1), self.execute(1000))

    def test_future_irrelevance(self):
        old = self.execute()
        self.data.loc[self.data.time.ge(self.t), "behavior_count"] = 999
        self.data.to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(old, self.execute())

    def test_join(self):
        x = self.execute()
        pairs = pd.read_parquet(self.root / uc.pair.X_NAME)
        joined = pairs.merge(x, on=uc.KEY, how="left", validate="many_to_one")
        self.assertEqual(len(joined), 5)
        self.assertFalse(joined[uc.FEATURES].isna().any().any())
        self.assertNotIn("user_id", pd.read_csv(self.audit))
        self.assertEqual(x.columns.tolist(), uc.KEY + uc.FEATURES)

    def test_gap(self):
        d = self.data.loc[self.data.time.ne(self.t - pd.Timedelta(hours=100))]
        d.to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Incomplete history"):
            self.execute()

    def test_stale_categories_preserve_outputs(self):
        self.execute()
        old = [p.read_bytes() for p in (self.out, self.audit)]
        p = self.root / uc.cat.NAME
        ref = pd.read_parquet(p)
        ref.loc[0, "cat_buyers_7d"] = 2
        ref.to_parquet(p, index=False)
        with self.assertRaisesRegex(ValueError, "Step 40"):
            self.execute()
        self.assertEqual(old, [p.read_bytes() for p in (self.out, self.audit)])

    def test_duplicate_pairs(self):
        p = self.root / uc.pair.X_NAME
        df = pd.read_parquet(p)
        pd.concat([df, df.iloc[:1]]).to_parquet(p, index=False)
        with self.assertRaisesRegex(ValueError, "Step 38"):
            self.execute()

    def test_wrong_mapping(self):
        p = self.root / uc.item.OUTPUT.name
        ref = pd.read_parquet(p)
        ref.loc[0, "item_category"] = "99"
        ref.to_parquet(p, index=False)
        with self.assertRaisesRegex(ValueError, "Step 39"):
            self.execute()
