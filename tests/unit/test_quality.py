"""Unit tests for the data checks, activity flags and hourly keys."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

# isort: split
import check_duplicates as dup
import check_outliers as outliers
import data_quality_check as quality
import inspect_data
import preprocess_data as prep

HEADER = "time,user_id,item_id,item_category,behavior_type\n"
ROW = "2025-11-18 07,001,002,03,4\n"
OTHER = "2025-11-18 08,001,002,03,4\n"


class InputTests(unittest.TestCase):
    """Each scenario operates on a new synthetic CSV only."""

    def setUp(self) -> None:
        """Create a synthetic, isolated data file."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input.csv"
        self.source.write_text(HEADER + ROW + OTHER + ROW, encoding="utf-8")

    def test_preview(self) -> None:
        """Preview code reads the chosen file and reports the sample shape."""
        with patch.object(inspect_data, "DATA_PATH", self.source):
            with redirect_stdout(io.StringIO()) as captured:
                inspect_data.main()
        self.assertIn("(3, 5)", captured.getvalue())

    def test_invalid_date(self) -> None:
        """Count occurrences of an impossible date, not just unique timestamps."""
        invalid = ROW.replace("11-18", "02-30")
        self.source.write_text(HEADER + invalid * 2 + OTHER, encoding="utf-8")
        with redirect_stdout(io.StringIO()) as captured:
            quality.check_data_quality(self.source)
        self.assertIn("time: 2 (66.6667%)", captured.getvalue())

    def test_invalid_code(self) -> None:
        """Reject an undeclared behavior."""
        frame = pd.read_csv(self.source, dtype="string")
        frame.loc[0, "behavior_type"] = "5"
        with self.assertRaisesRegex(ValueError, "behavior"):
            prep._validate(frame)

    def test_bad_id(self) -> None:
        """Reject an unexpected nonnumeric ID."""
        frame = pd.read_csv(self.source, dtype="string")
        frame.loc[0, "item_id"] = "-1"
        with self.assertRaisesRegex(ValueError, "item_id"):
            prep._validate(frame)

    def test_missing(self) -> None:
        """Missing mandatory values stop partitioning."""
        self.source.write_text(HEADER + ROW.replace("001", ""), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing"):
            dup.check_duplicates(self.source)

    def test_empty(self) -> None:
        """A header alone cannot pass the audit."""
        self.source.write_text(HEADER, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no data"):
            dup.check_duplicates(self.source)

    def test_cross_batch(self) -> None:
        """One extra event spans batches, with no repeat inside a batch."""
        result = dup.check_duplicates(self.source, chunk_size=2)
        self.assertEqual(
            (result["unique"], result["within"], result["missed"]), (2, 0, 1)
        )

    def test_batch_invariance(self) -> None:
        """Changing the batch boundary preserves global key counts."""
        for size in (1, 2, 3):
            with self.subTest(size=size):
                stats = dup.check_duplicates(self.source, chunk_size=size)
                self.assertEqual((stats["groups"], stats["purchase_extra"]), (1, 1))

    def test_conflicting_category(self) -> None:
        """A category change within one key is flagged."""
        self.source.write_text(
            HEADER + ROW + ROW.replace("03,", "04,"), encoding="utf-8"
        )
        self.assertEqual(dup.check_duplicates(self.source, 1)["conflicts"], 1)

    def test_leading_zero(self) -> None:
        """A zero-padded identifier must not merge with its integer spelling."""
        self.source.write_text(HEADER + ROW + ROW.replace("001", "1"), encoding="utf-8")
        result = outliers.user_activity(self.source, 1)
        self.assertEqual(set(result.index), {"001", "1"})


class FlagTests(unittest.TestCase):
    """Exercise two-sided flags, threshold equality and zero variance."""

    @staticmethod
    def _review(values: list[int]) -> pd.DataFrame:
        sample = pd.DataFrame({"raw_events": values, "unique_events": values})
        return outliers.flag_activity(sample)[1]

    def test_iqr_boundary(self) -> None:
        """With Q1=2 and Q3=4, exactly 7 is on the upper fence."""
        flags = self._review([1, 2, 3, 4, 7])
        self.assertFalse(flags.raw_events_iqr.any())

    def test_constant(self) -> None:
        """Zero spread does not flag any constant values."""
        flags = self._review([9] * 20)
        self.assertFalse(flags.filter(regex="iqr|sigma3").any().any())

    def test_two_tails(self) -> None:
        """Both high and low activity can be marked by the three-sigma rule."""
        flags = self._review([1] + [20] * 20 + [39])
        self.assertEqual(flags.index[flags.raw_events_sigma3].tolist(), [0, 21])

    def test_sigma_boundary(self) -> None:
        """A value exactly three population standard deviations above the mean stays."""
        flags = self._review([1] * 9 + [11])
        self.assertFalse(flags.raw_events_sigma3.any())
