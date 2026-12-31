"""Step 40 tests with hand-calculated values and no purchase label files."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_category_features as cat


class CategoryFeatureTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "events.parquet"
        self.out = self.root / cat.NAME
        self.audit = self.root / "audit.csv"
        self.t = pd.Timestamp("2025-11-28")
        rows = [(h, "9", "99", "9", 1, 1) for h in range(-168, 0)]
        rows.extend(
            [
                (-169, "1", "11", "01", 4, 3),
                (0, "1", "10", "01", 4, 5),
                (-168, "01", "10", "01", 4, 2),
                (-2, "01", "11", "01", 4, 1),
                (-1, "01", "10", "01", 1, 4),
                (-40, "1", "10", "01", 3, 2),
                (-99, "1", "11", "01", 1, 5),
                (-24, "01", "20", "1", 1, 3),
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
        self.data.sample(frac=1, random_state=10).to_parquet(
            self.source, index=False, row_group_size=8
        )
        self.users = self.root / "user_features_7d.parquet"
        self.pairs = self.root / cat.pair.X_NAME
        self.items = self.root / cat.item.OUTPUT.name
        self.save(
            self.users,
            ["user_id", "user_events_7d", "user_cats_7d"],
            [("01", 10, 2), ("1", 7, 1), ("9", 168, 1)],
        )
        self.save(
            self.items,
            ["item_id", cat.CAT, "item_users_7d", "item_buyers_7d"],
            [
                ("10", "01", 2, 1),
                ("11", "01", 2, 1),
                ("20", "1", 1, 0),
                ("99", "9", 1, 0),
            ],
        )
        self.save(
            self.pairs,
            ["user_id", "item_id", cat.CAT, "pair_bought_7d"],
            [
                ("01", "10", "01", 1),
                ("01", "11", "01", 1),
                ("1", "10", "01", 0),
                ("1", "11", "01", 0),
                ("01", "20", "1", 0),
                ("9", "99", "9", 0),
            ],
        )

    def save(self, path, cols, rows):
        f = pd.DataFrame(rows, columns=cols)
        f["cutoff"] = self.t
        f.to_parquet(path, index=False)

    def execute(self, size=2):
        with redirect_stdout(StringIO()):
            cat.run(self.source, self.root, self.audit, size, ("2025-11-28",))
        return pd.read_parquet(self.out)

    def test_cross_item_deduplication(self):
        x = self.execute().set_index(cat.CAT)
        self.assertEqual(set(x.index), {"01", "1", "9"})
        r = x.loc["01"]
        self.assertEqual((r.cat_item_count_7d, r.cat_events_7d), (2, 14))
        self.assertEqual((r.cat_users_7d, r.cat_buyers_7d), (2, 1))
        self.assertEqual(r.cat_buyer_share_7d, 0.5)
        self.assertEqual(x.loc["1", "cat_buyer_share_7d"], 0)
        a = pd.read_csv(self.audit).iloc[0]
        self.assertEqual((a.buyer_item_pairs, a.buyer_category_pairs), (2, 1))
        self.assertNotIn("user_id", a.index)

    def test_batch_invariance(self):
        pd.testing.assert_frame_equal(self.execute(1), self.execute(999))

    def test_outside_window(self):
        old = self.execute()
        outside = (self.data.time >= self.t) | (self.data.time < self.t - cat.user.WEEK)
        self.data.loc[outside, "behavior_count"] = 999
        self.data.to_parquet(self.source, index=False)
        pd.testing.assert_frame_equal(old, self.execute())

    def test_join_cardinality(self):
        x = self.execute()
        joined = pd.read_parquet(self.pairs).merge(
            x, on=cat.KEY, how="left", validate="many_to_one"
        )
        self.assertEqual(len(joined), 6)
        self.assertFalse(joined[cat.FEATURES].isna().any().any())

    def test_gap(self):
        self.data.loc[self.data.time.ne(self.t - pd.Timedelta(hours=150))].to_parquet(
            self.source, index=False
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.execute()

    def test_conflicting_mapping(self):
        self.data.loc[
            self.data.item_id.eq("11") & self.data.user_id.eq("1"), cat.CAT
        ] = "8"
        self.data.to_parquet(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.execute()

    def test_stale_users(self):
        f = pd.read_parquet(self.users)
        f.loc[0, "user_events_7d"] += 1
        f.to_parquet(self.users, index=False)
        with self.assertRaisesRegex(ValueError, "Step 37"):
            self.execute()

    def test_swapped_buyers_preserve_item_totals(self):
        self.execute()
        before = [p.read_bytes() for p in (self.out, self.audit)]
        f = pd.read_parquet(self.pairs)
        f.loc[[0, 2], "pair_bought_7d"] = [0, 1]
        f.to_parquet(self.pairs, index=False)
        with self.assertRaisesRegex(ValueError, "Step 38 category"):
            self.execute()
        self.assertEqual(before, [p.read_bytes() for p in (self.out, self.audit)])

    def test_stale_items(self):
        f = pd.read_parquet(self.items)
        f.loc[0, cat.CAT] = "1"
        f.to_parquet(self.items, index=False)
        with self.assertRaisesRegex(ValueError, "Step 39"):
            self.execute()
