"""Step 46. Profile calculations, repeated users and validation isolation."""

import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

# isort: split
import profile_feature_quality as q


class DistributionTests(unittest.TestCase):
    def test_quantiles_and_variance(self):
        values = [0, 0, 2, 3, 5, 5, 5, 12]
        p = q.describe(Counter(values), 10)
        self.assertEqual(p["null_pct"], 20)
        self.assertEqual(p["zero_pct_valid"], 25)
        self.assertEqual(p["mode"], 5)
        self.assertAlmostEqual(p["variance"], np.var(values))
        for name, prob in q.QUANTILES.items():
            self.assertAlmostEqual(p[name], np.quantile(values, prob))

    def test_empty_and_constant(self):
        empty = q.describe(Counter(), 4)
        self.assertTrue(q.screen(empty)["all_missing"])
        self.assertNotIn("variance", empty)
        constant = q.describe(Counter([3, 3]), 5)
        self.assertEqual(constant["variance"], 0)
        self.assertTrue(q.screen(constant)["constant_observed"])

    def test_cutoffs(self):
        stats = q.describe(Counter({0: 99, 1: 1}), 1000)
        self.assertTrue(q.screen(stats)["high_missing"])
        self.assertTrue(q.screen(stats)["dominant_value"])
        stats["minmax_variance"] = q.LOW_VAR
        self.assertFalse(q.screen(stats)["low_variance"])
        self.assertTrue(
            q.screen(q.describe(Counter({0: 20000, 1: 1}), 20001))["low_variance"]
        )

    def test_rescaling(self):
        x = q.describe(Counter([0, 1, 2]), 3)
        y = q.describe(Counter([100, 110, 120]), 3)
        self.assertAlmostEqual(x["minmax_variance"], y["minmax_variance"])


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / q.matrix.NAME
        self.ref = self.root / q.matrix.REPORT.name
        self.a, self.b = q.user.CUTOFFS
        base = pd.DataFrame({s: [1, 1, 1] for s in q.matrix.FEATURES})
        base["user_id"] = ["01", "1", "01"]
        base["item_id"] = ["8", "8", "9"]
        base["item_category"] = "3"
        base["user_items_7d"] = [2, 1, 2]
        base["user_events_7d"] = [10, 4, 10]
        base["pair_views_7d"] = [1, 2, 3]
        base["pair_cart_7d"] = [0, 1, 1]
        base["pair_carts_7d"] = [0, 1, 1]
        base[q.CART] = pd.array([None, 5, 4], dtype="Int16")
        base["item_buyers_7d"] = [1, 1, 0]
        base[q.REPEAT] = [0.0, 0.0, np.nan]
        self.d = pd.concat(
            [base.assign(cutoff=pd.Timestamp(t)) for t in (self.a, self.b)],
            ignore_index=True,
        )
        self.d.to_parquet(self.path, index=False)
        self.d[q.user.KEY + q.user.FEATURES].drop_duplicates().to_parquet(
            self.root / "user_features_7d.parquet", index=False
        )
        pd.DataFrame(
            dict(
                cutoff=[self.a, self.b],
                matrix_rows=3,
                candidate_pairs=3,
                cart_recency_nulls=1,
                repeat_share_nulls=1,
                other_nulls=0,
            )
        ).to_csv(self.ref, index=False)

    def build(self, size=2):
        with redirect_stdout(StringIO()):
            q.run(local=self.root, tables=self.root, batch_size=size)
        return [pd.read_csv(self.root / file) for file in (q.PROFILE, q.SCREEN)]

    def test_two_grains(self):
        p, f = self.build()
        self.assertEqual((len(p), len(f)), (86, 43))
        s = p[(p.feature == "user_events_7d") & (p.cutoff == self.a)].set_index("level")
        self.assertEqual(s.loc["user", "mean"], 7)
        self.assertEqual(s.loc["pair", "mean"], 8)
        self.assertEqual(set(f.cutoff), {self.a})
        self.assertFalse({"user_id", "item_id", "buy_next_7d"}.intersection(p.columns))

    def test_batch_independence(self):
        output = self.build(1)
        self.d.sample(frac=1, random_state=5).to_parquet(self.path, index=False)
        for expected, actual in zip(output, self.build(10), strict=True):
            pd.testing.assert_frame_equal(expected, actual)

    def test_B_cannot_change_flags(self):
        profiles, flags = self.build()
        self.d.loc[3:, "pair_views_7d"] = 1
        self.d.to_parquet(self.path, index=False)
        other, new = self.build()
        self.assertFalse(profiles.equals(other))
        pd.testing.assert_frame_equal(flags, new)

    def test_duplicate_across_batches(self):
        self.d.loc[2, "item_id"] = "8"
        self.d.to_parquet(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            self.build(1)

    def test_stale_user(self):
        self.d.loc[0, "user_events_7d"] = 9
        self.d.to_parquet(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Step 37"):
            self.build()

    def test_bad_observation(self):
        for name, value in [
            (q.CART, 2),
            (q.REPEAT, 2.0),
            ("pair_recency_h", 169),
            ("pair_views_7d", -1),
            ("pair_bought_7d", 2),
        ]:
            with self.subTest(name=name):
                d = self.d.copy()
                d.loc[0, name] = value
                with self.assertRaises(ValueError):
                    q.validate(d)
        for value in (np.nan, np.inf):
            d = self.d.copy()
            d["cat_buyer_share_7d"] = value
            with self.assertRaises(ValueError):
                q.validate(d)

    def test_stale_audit_keeps_reports(self):
        self.build()
        paths = [self.root / q.PROFILE, self.root / q.SCREEN]
        before = [p.read_bytes() for p in paths]
        ref = pd.read_csv(self.ref)
        ref.loc[1, "matrix_rows"] = 4
        ref.to_csv(self.ref, index=False)
        with self.assertRaisesRegex(ValueError, "Step 45"):
            self.build()
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_size(self):
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.build(0)
