"""Synthetic inputs for the SQLite 3NF import and read-only queries."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
import build_sqlite as loader
import shopping_db

H1, H2 = datetime(2025, 12, 1, 23), datetime(2025, 12, 2)
SAMPLE = [
    (H2, "007", "001", "03", 1, 3),
    (H1, "7", "001", "03", 4, 2),
    (H1, "007", "002", "04", 3, 1),
    (H2, "007", "001", "03", 4, 1),
]


class ShoppingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "test.sqlite3"
        self.source = self.folder / "test.parquet"
        self.write(SAMPLE)

    def write(self, rows):
        schema = pa.schema(
            list(
                zip(
                    loader.FIELDS,
                    [
                        pa.timestamp("us"),
                        pa.string(),
                        pa.string(),
                        pa.string(),
                        pa.uint8(),
                        pa.uint32(),
                    ],
                )
            )
        )
        data = pa.Table.from_pylist(
            [dict(zip(loader.FIELDS, row)) for row in rows], schema=schema
        )
        pq.write_table(data, self.source, row_group_size=2)

    def test_round_trip(self):
        result = loader.build(self.source, self.path, 1)
        self.assertEqual([result[k] for k in loader.DIMS], [2, 2, 2, 2])
        self.assertEqual(result["by_code"], [(1, 1, 3), (3, 1, 1), (4, 2, 3)])
        self.assertEqual(result, loader.build(self.source, self.folder / "alt.db", 9))
        with closing(sqlite3.connect(self.path)) as db:
            restored = db.execute("SELECT * FROM v_user_behavior").fetchall()
            self.assertCountEqual(restored, [(str(row[0]), *row[1:]) for row in SAMPLE])
            indexes = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_schema WHERE type='index'"
                )
            }
            self.assertTrue(
                {"idx_behavior_item", "idx_behavior_time", "idx_item_category"}
                <= indexes
            )

    def test_cross_batch_errors(self):
        for bad in [
            SAMPLE[0],
            (H2, "7", "001", "05", 2, 1),
            (H1, "7", "002", "04", 0, 2),
            (H2, "7", "002", "04", 3, 0),
            (H1, None, "002", "04", 3, 1),
            (H1.replace(minute=30), "7", "002", "04", 3, 1),
        ]:
            with self.subTest(row=bad):
                self.write(SAMPLE + [bad])
                with self.assertRaises((sqlite3.IntegrityError, ValueError)):
                    loader.build(self.source, self.path, 2)
                self.assertFalse(self.path.exists())

    def test_empty_input(self):
        self.write([])
        with self.assertRaises(ValueError):
            loader.build(self.source, self.path)
        self.assertFalse(self.path.exists())

    def test_reference_guard(self):
        with self.assertRaisesRegex(ValueError, "Stage-one"):
            loader.build(self.source, self.path, check_stage1=True)
        self.assertFalse(self.path.exists())

    def test_existing_file(self):
        self.path.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            loader.build(self.source, self.path)
        self.assertEqual(self.path.read_bytes(), b"original")

    def test_foreign_keys(self):
        loader.build(self.source, self.path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO dim_item VALUES ('3','9999')")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO fact_user_behavior VALUES ('8',1,'001',1,1)")

    def test_reader(self):
        loader.build(self.source, self.path)
        lookup = shopping_db.query(
            "SELECT COUNT(*) AS n FROM v_user_behavior WHERE user_id=?",
            ("007",),
            self.path,
        )
        self.assertEqual(lookup.at[0, "n"], 3)
        sql = (loader.ROOT / "sql/behavior_totals.sql").read_text(encoding="utf-8")
        result = shopping_db.query(sql, path=self.path)
        self.assertEqual(result.raw_events.sum(), 7)
        self.assertAlmostEqual(result.raw_pct.sum(), 100, places=3)
        with self.assertRaises((sqlite3.Error, pd.errors.DatabaseError)):
            shopping_db.query("DELETE FROM dim_user", path=self.path)
