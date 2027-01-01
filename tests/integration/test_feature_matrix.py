"""Step 45. Keyed integration, label isolation and staged publication."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import build_feature_matrix as m


class FeatureMatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = self.root / "out.csv"
        self.reference = self.root / "pairs.csv"
        self.out = self.root / m.NAME
        self.day = "2025-11-28"
        self.x = m.pair.X_NAME
        self.y = m.pair.Y_NAME
        self.user = m.SPECS[0][0]
        self.item = m.SPECS[1][0]
        self.uc = m.SPECS[3][0]
        self.save(
            self.x,
            m.IDS[1:] + m.pair.FEATURES,
            [
                ["01", "01", "7", 1, 1, 1, 2, 0, 1, 0, 1, 2],
                ["01", "1", "7", 1, 1, 0, 4, 0, 0, 0, 1, None],
                ["1", "01", "7", 0, 0, 0, 1, 0, 0, 1, 1, None],
            ],
        )
        self.save(
            self.y,
            m.pair.PAIR + [m.TARGET],
            [["1", "01", 0], ["01", "1", 1], ["01", "01", 0]],
        )
        self.save(
            self.user,
            ["user_id", *m.user.FEATURES, "user_buy_next_7d"],
            [
                ["1", 1, 1.0, 1, 1, 1, 1, 1, 1, 0, 1],
                ["01", 1, 0.0, 2, 0, 3, 2, 1, 0, 1, 1],
            ],
        )
        self.save(
            self.item,
            ["item_id", "item_category", *m.item.FEATURES],
            [["1", "7", 1, 0.0, None, 1, 0, 0], ["01", "7", 2, 0.5, 0.0, 1, 1, 1]],
        )
        self.save(m.cat.NAME, [m.cat.CAT, *m.cat.FEATURES], [["7", 4, 0.5, 2, 2, 1]])
        self.save(
            self.uc,
            [*m.uc.IDS, *m.uc.FEATURES],
            [["01", "7", 1.0, 1, 0, 2, 2], ["1", "7", 1.0, 0, 1, 1, 1]],
        )
        pd.DataFrame(
            [
                dict(
                    cutoff=self.day,
                    users=2,
                    candidate_pairs=3,
                    positive_pairs=1,
                    negative_pairs=2,
                    future_purchase_pairs=4,
                    missed_pairs=3,
                )
            ]
        ).to_csv(self.reference, index=False)

    def save(self, name, cols, rows):
        d = pd.DataFrame(rows, columns=cols)
        d["cutoff"] = pd.Timestamp(self.day)
        if m.CART in d:
            d[m.CART] = d[m.CART].astype("Int16")
        d.to_parquet(self.root / name, index=False)

    def edit(self, name, col, value, row=0):
        d = pd.read_parquet(self.root / name)
        d.loc[row, col] = value
        d.to_parquet(self.root / name, index=False)

    def build(self, size=1, dates=None):
        with redirect_stdout(StringIO()):
            m.run(
                local=self.root,
                report=self.report,
                reference=self.reference,
                batch_size=size,
                cutoffs=(self.day,) if dates is None else dates,
            )
        return pd.read_parquet(self.out)

    def test_join_and_missingness(self):
        d = self.build()
        self.assertEqual(d.columns.tolist(), m.IDS + m.FEATURES)
        self.assertEqual(d.shape, (3, 38))
        self.assertEqual(d.user_events_7d.tolist(), [3, 3, 1])
        self.assertEqual(d.item_users_7d.tolist(), [2, 1, 2])
        self.assertEqual(d.uc_items_7d.tolist(), [2, 2, 1])
        self.assertNotIn(m.TARGET, d)
        self.assertNotIn("user_buy_next_7d", d)
        self.assertEqual(d[m.CART].isna().tolist(), [False, True, True])
        self.assertEqual(d[m.REPEAT].isna().tolist(), [False, True, False])
        audit = pd.read_csv(self.report).iloc[0]
        self.assertEqual(audit.coverage_pct, 25)
        self.assertEqual(audit.positive_pairs, 1)
        self.assertEqual(audit.other_nulls, 0)

    def test_no_label_leakage(self):
        expected = self.build()
        self.edit(self.y, m.TARGET, 1, 0)
        self.edit(self.y, m.TARGET, 0, 1)
        self.edit(self.user, "user_buy_next_7d", 0)
        pd.testing.assert_frame_equal(self.build(10), expected)

    def test_two_windows_same_identifiers(self):
        later = "2025-12-05"
        for path in self.root.glob("*.parquet"):
            d = pd.read_parquet(path)
            new = d.assign(cutoff=pd.Timestamp(later))
            if path.name == self.user:
                new.loc[1, "user_active_days_7d"] = 2
            pd.concat([new, d], ignore_index=True).to_parquet(path, index=False)
        audit = pd.read_csv(self.reference)
        pd.concat([audit, audit.assign(cutoff=later)]).to_csv(
            self.reference, index=False
        )
        d = self.build(dates=(self.day, later))
        self.assertEqual(d.user_active_days_7d.tolist(), [1, 1, 1, 2, 2, 1])
        self.assertFalse(d.duplicated(m.pair.KEY).any())

    def test_duplicate_candidate_across_batches(self):
        d = pd.read_parquet(self.root / self.x)
        pd.concat([d, d.iloc[:1]]).to_parquet(self.root / self.x, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            self.build()

    def test_duplicate_reference(self):
        d = pd.read_parquet(self.root / self.item)
        pd.concat([d, d]).to_parquet(self.root / self.item, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate keys"):
            self.build()

    def test_missing_user(self):
        self.edit(self.user, "user_id", "other")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.build()

    def test_unknown_target_key(self):
        self.edit(self.y, "item_id", "other")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.build()

    def test_wrong_category(self):
        self.edit(self.item, "item_category", "07")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.build()

    def test_wrong_null(self):
        self.edit(self.x, m.CART, 0, 1)
        with self.assertRaisesRegex(ValueError, "missing-value"):
            self.build()

    def test_invalid_share(self):
        self.edit(self.uc, "uc_event_share_7d", 0.8)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            self.build()

    def test_invalid_label(self):
        self.edit(self.y, m.TARGET, 2)
        with self.assertRaisesRegex(ValueError, "binary"):
            self.build()

    def test_failed_audit_preserves_outputs(self):
        self.build()
        before = [p.read_bytes() for p in (self.out, self.report)]
        self.edit(self.y, m.TARGET, 1)
        with self.assertRaisesRegex(ValueError, "Step 38 audit mismatch"):
            self.build()
        self.assertEqual(before, [p.read_bytes() for p in (self.out, self.report)])

    def test_arguments(self):
        for dates in [(), (self.day, self.day), ("2025-12-05 01:00",)]:
            with self.assertRaisesRegex(ValueError, "midnight"):
                self.build(dates=dates)
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.build(size=0)
