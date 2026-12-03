import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from big_data.spark_batch import load_rows


class SparkBatchSourceTests(unittest.TestCase):
    def test_batch_source_excludes_private_reports_and_rejected_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE reports(category,severity,latitude,longitude,observed_at,created_at,verification_status,observation_kind)")
                db.executemany("INSERT INTO reports VALUES(?,?,?,?,?,?,?,?)", [
                    ("pothole", 3, 12.9, 77.6, "2026-12-01T09:00:00Z", "2026-12-01T09:00:00Z", "verified", "environmental"),
                    ("harassment", 5, 0, 0, "2026-12-01T09:00:00Z", "2026-12-01T09:00:00Z", "unverified", "crime_report"),
                    ("lighting", 4, 12.9, 77.6, "2026-12-01T09:00:00Z", "2026-12-01T09:00:00Z", "rejected", "environmental"),
                ])
                db.commit()
            rows = load_rows(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], "pothole")


if __name__ == "__main__":
    unittest.main()
