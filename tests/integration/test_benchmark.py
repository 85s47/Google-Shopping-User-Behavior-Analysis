"""Verify independent reader processes against tiny synthetic inputs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
import benchmark_readers as benchmark


class ReaderTests(unittest.TestCase):
    """Use distinct Python processes just like the measured runs."""

    def setUp(self) -> None:
        """Prepare a five-column CSV without any real identifiers."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input.csv"
        frame = pd.DataFrame(
            {
                "time": ["2025-12-01 00"] * 5,
                "user_id": ["001"] * 5,
                "item_id": ["007"] * 5,
                "item_category": ["22"] * 5,
                "behavior_type": ["1", "2", "1", "4", "3"],
            }
        )
        frame.to_csv(self.source, index=False)
        self.expected = dict.fromkeys(benchmark.METRICS, 0)
        self.expected.update(rows=5, views=2, favorites=1, carts=1, purchases=1)

    def test_readers(self) -> None:
        """Both engines must match independently specified counts."""
        for engine in benchmark.ENGINES:
            with self.subTest(engine=engine):
                result = benchmark._run(self.source, engine, self.expected)
                self.assertEqual(result["views"], 2)

    def test_mismatch(self) -> None:
        """Incorrect reference values must stop a performance comparison."""
        self.expected["views"] += 1
        with self.assertRaisesRegex(ValueError, "views"):
            benchmark._run(self.source, "Pandas", self.expected)
