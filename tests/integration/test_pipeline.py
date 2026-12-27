"""Verify behavior consolidation, aggregation and audit failures in a sandbox."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

# isort: split
import build_base_tables as base
import check_outliers as outliers
import generate_quality_report as audit
import preprocess_data as prep

CSV = (
    "time,user_id,item_id,item_category,behavior_type\n"
    "2025-11-18 07,001,002,03,4\n"
    "2025-11-18 07,1,002,03,1\n"
    "2025-11-18 07,001,002,03,4\n"
    "2025-11-18 08,001,002,03,4\n"
    "2025-11-18 08,001,003,04,2\n"
    "2025-11-18 08,1,002,03,3\n"
)


class PipelineTests(unittest.TestCase):
    """Rebuild a small independent project for each test case."""

    def setUp(self) -> None:
        """Create reference flags and clean events under a temporary root."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "data/raw/user_behavior.csv"
        self.flags = self.root / "data/interim/user_activity_flags.parquet"
        self.raw.parent.mkdir(parents=True)
        self.flags.parent.mkdir(parents=True)
        self.raw.write_text(CSV, encoding="utf-8")
        users = outliers.user_activity(self.raw, chunk_size=2)
        _, review = outliers.flag_activity(users)
        review.reset_index().to_parquet(self.flags, index=False)
        with redirect_stdout(io.StringIO()):
            self.clean = prep.preprocess(self.root, chunk_size=2)

    def _tables(self) -> Path:
        with patch.object(base, "BATCH_SIZE", 1), redirect_stdout(io.StringIO()):
            return base.build_base_tables(self.root)

    def test_consolidation(self) -> None:
        """Each unique key appears once and every original row remains counted."""
        events = pd.read_parquet(self.clean)
        self.assertEqual((len(events), events.behavior_count.sum()), (5, 6))
        self.assertFalse(events.duplicated(prep.KEY).any())
        self.assertEqual(self.raw.read_text(encoding="utf-8"), CSV)

    def test_protected_output(self) -> None:
        """A second preprocessing run must leave the original file intact."""
        old = self.clean.read_bytes()
        with self.assertRaises(FileExistsError):
            prep.preprocess(self.root)
        self.assertEqual(old, self.clean.read_bytes())

    def test_distinct_counts(self) -> None:
        """One buyer appearing across hours is counted once per item."""
        data = pd.read_parquet(self._tables() / "item_base.parquet").set_index(
            "item_id"
        )
        columns = [
            "distinct_users",
            "distinct_buyers",
            "raw_purchases",
            "unique_purchases",
        ]
        self.assertEqual(data.loc["002", columns].tolist(), [2, 1, 3, 2])

    def test_time_grouping(self) -> None:
        """Both hours keep their distinct active users despite tiny batches."""
        data = pd.read_parquet(self._tables() / "time_base.parquet")
        self.assertEqual(data.distinct_users.tolist(), [2, 2])

    def test_stale_flags(self) -> None:
        """A stale reference prevents publishing partial outputs."""
        flags = pd.read_parquet(self.flags)
        flags.loc[0, "raw_events"] += 1
        flags.to_parquet(self.flags, index=False)
        with self.assertRaises(ValueError):
            self._tables()
        self.assertFalse((self.flags.parent / "base_tables").exists())

    def test_report(self) -> None:
        """The report uses the synthetic counts and does not expose user rows."""
        self._tables()
        text = audit.generate_report(self.root).read_text(encoding="utf-8")
        self.assertIn("| 合计 | 6 | 100.00% | 5 | 1 |", text)
        self.assertIn("全量核对通过", text)

    def test_shifted_count(self) -> None:
        """Swapped counts within the same user and code must be detected."""
        raw = pd.read_csv(self.raw, dtype="string")
        clean = pd.read_parquet(self.clean)
        mask = clean.behavior_type.eq(4)
        clean.loc[mask, "behavior_count"] = clean.loc[
            mask, "behavior_count"
        ].to_numpy()[::-1]
        with self.assertRaisesRegex(ValueError, "behavior_count"):
            audit._compare_bucket(raw, clean)

    def test_bad_summary(self) -> None:
        """A damaged hour total must not replace an earlier successful report."""
        path = self._tables() / "time_base.parquet"
        report = audit.generate_report(self.root)
        before = report.read_bytes()
        hours = pd.read_parquet(path)
        hours.loc[0, "raw_events"] += 1
        hours.to_parquet(path, index=False)
        with self.assertRaises(ValueError):
            audit.generate_report(self.root)
        self.assertEqual(report.read_bytes(), before)
