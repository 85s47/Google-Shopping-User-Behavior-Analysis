"""Step 47 regression checks for the training-only correlation report."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

# isort: split
import analyze_feature_correlations as corr


class CorrelationTests(unittest.TestCase):
    def test_pandas_reference(self):
        rng = np.random.default_rng(70)
        x = rng.normal(size=(73, 11))
        x[rng.random(x.shape) < 0.25] = np.nan
        x[0] = np.nan
        x[:, 1] = -x[:, 0]
        expected = pd.DataFrame(x).corr(min_periods=2).to_numpy()
        valid = np.isfinite(x).astype(int)
        for size in (1, 7, 100):
            acc = corr.Moments(x.shape[1])
            for start in range(0, len(x), size):
                acc.add(x[start : start + size])
            np.testing.assert_array_equal(acc.n, valid.T @ valid)
            np.testing.assert_allclose(acc.result(), expected, atol=1e-12)

    def test_large_offset(self):
        x = np.arange(9, dtype=float)
        acc = corr.Moments(2)
        for block in np.array_split(x, 3):
            acc.add(np.column_stack([1e10 + block, 5 - block]))
        self.assertAlmostEqual(acc.result()[0, 1], -1)

    def test_constant_on_overlap(self):
        acc = corr.Moments(2)
        acc.add(np.array([[0, np.nan], [1, 5], [1, 7]]))
        self.assertEqual(acc.n[0, 1], 2)
        self.assertTrue(np.isnan(acc.result()[0, 1]))
        self.assertEqual(acc.result()[0, 0], 1)

    def test_infinite(self):
        with self.assertRaisesRegex(ValueError, "Infinite"):
            corr.Moments(2).add(np.array([[1.0, np.inf]]))


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tables = self.root / "tables"
        self.tables.mkdir()
        self.path = self.tables / corr.REPORT
        self.audit = self.tables / corr.quality.PROFILE
        stats = []
        for level, (name, fields) in corr.SOURCES.items():
            df = pd.DataFrame({f: np.arange(1.0, 6.0) for f in fields})
            df[fields[1]] = -df[fields[0]]
            if level == "pair":
                df["pair_cart_7d"] = [1, 1, 1, 0, 0]
                df["pair_cart_recency_h"] = [1, 2, 3, np.nan, np.nan]
                df["item_repeat_share_7d"] = [np.nan, np.nan, 0, 1, 1]
            for f in fields:
                stats.append(
                    dict(
                        cutoff=corr.CUTOFF,
                        level=level,
                        feature=f,
                        rows=len(df),
                        valid=df[f].count(),
                        mean=df[f].mean(),
                        variance=df[f].var(ddof=0),
                    )
                )
            df["cutoff"] = pd.Timestamp(corr.CUTOFF)
            df["unrelated"] = np.inf
            holdout = df.copy()
            holdout["cutoff"] = pd.Timestamp(corr.user.CUTOFFS[1])
            holdout[fields[0]] = np.inf
            pd.concat([df, holdout], ignore_index=True).to_parquet(self.root / name)
        pd.DataFrame(stats).to_csv(self.audit, index=False)

    def test_window_and_outputs(self):
        corr.run(self.root, self.root, batch_size=2)
        data = pd.read_csv(self.path)
        self.assertEqual(
            data.groupby("level").size().to_dict(), {"user": 36, "pair": 561}
        )
        self.assertTrue(data.cutoff.eq(corr.CUTOFF).all())
        self.assertFalse(data.duplicated(["level", "feature_x", "feature_y"]).any())
        self.assertTrue(data.loc[data.pearson_r.eq(-1), "review"].any())
        self.assertTrue(data.review.eq(data.pearson_r.abs().ge(corr.THRESHOLD)).all())
        insufficient = data.loc[data.status.eq("insufficient_rows")]
        self.assertEqual(insufficient.n_valid.tolist(), [1])
        constant = data.loc[data.status.eq("constant_on_overlap")]
        self.assertEqual(constant.n_valid.tolist(), [3])
        self.assertTrue(data.loc[data.status.ne("ok"), "pearson_r"].isna().all())
        for level, (_, fields) in corr.SOURCES.items():
            svg = self.root / "figures" / f"correlation_{level}_7d.svg"
            cells = ET.parse(svg).findall(".//{*}g/{*}title")
            self.assertEqual(len(cells), len(fields) ** 2)
            self.assertTrue(all("n = " in c.text for c in cells))
            if level == "pair":
                self.assertIn(">NA</text>", svg.read_text())

    def test_stale_profile(self):
        self.path.write_text("previous result")
        df = pd.read_csv(self.audit)
        df.loc[df.level.eq("pair"), "variance"] += 1
        df.to_csv(self.audit, index=False)
        with self.assertRaisesRegex(ValueError, "moment mismatch"):
            corr.run(self.root, self.root)
        self.assertEqual(self.path.read_text(), "previous result")
        self.assertFalse((self.root / "figures").exists())

    def test_incorrect_valid_count(self):
        df = pd.read_csv(self.audit)
        df.loc[0, "valid"] -= 1
        df.to_csv(self.audit, index=False)
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            corr.run(self.root, self.root)

    def test_empty_batch_size(self):
        with self.assertRaisesRegex(ValueError, "batch size"):
            corr.run(self.root, self.root, batch_size=0)
