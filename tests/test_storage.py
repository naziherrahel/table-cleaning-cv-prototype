from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from table_cleaning_cv.integrations.pyrus.service import PyrusSyncResult
from table_cleaning_cv.storage import (
    fetch_pending_pyrus_events,
    get_run_artifacts,
    initialize_event_store,
    record_pyrus_sync_results,
    upsert_normalized_events,
    upsert_run_artifacts,
)


class StorageTests(unittest.TestCase):
    def test_upsert_normalized_events_persists_and_updates_rows(self) -> None:
        with TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite"
            initialize_event_store(db_path)

            upsert_normalized_events(
                db_path,
                [
                    {
                        "event_id": "evt-1",
                        "dedupe_key": "evt-1",
                        "event_type": "table_empty",
                        "deployment_id": "dep-1",
                        "restaurant_id": "ru-1",
                        "camera_id": "cam-1",
                        "table_id": "1",
                        "relative_timestamp_sec": 10.0,
                        "source_run_id": "run-1",
                    }
                ],
            )
            upsert_normalized_events(
                db_path,
                [
                    {
                        "event_id": "evt-1",
                        "dedupe_key": "evt-1",
                        "event_type": "approach_after_empty",
                        "deployment_id": "dep-1",
                        "restaurant_id": "ru-1",
                        "camera_id": "cam-1",
                        "table_id": "1",
                        "relative_timestamp_sec": 22.0,
                        "source_run_id": "run-1",
                    }
                ],
            )

            connection = sqlite3.connect(db_path)
            try:
                row = connection.execute(
                    "SELECT event_type, relative_timestamp_sec FROM normalized_events WHERE event_id = ?",
                    ("evt-1",),
                ).fetchone()
            finally:
                connection.close()

            self.assertEqual(row[0], "approach_after_empty")
            self.assertAlmostEqual(float(row[1]), 22.0)

    def test_record_pyrus_sync_results_persists_status(self) -> None:
        with TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite"
            initialize_event_store(db_path)
            upsert_normalized_events(
                db_path,
                [
                    {
                        "event_id": "evt-1",
                        "dedupe_key": "evt-1",
                        "event_type": "table_empty",
                        "relative_timestamp_sec": 10.0,
                        "source_run_id": "run-1",
                    }
                ],
            )

            record_pyrus_sync_results(
                db_path,
                [PyrusSyncResult(event_id="evt-1", synced=True, task_id=321)],
            )

            connection = sqlite3.connect(db_path)
            try:
                row = connection.execute(
                    "SELECT synced, task_id FROM pyrus_sync_log WHERE event_id = ?",
                    ("evt-1",),
                ).fetchone()
            finally:
                connection.close()

            self.assertEqual(row[0], 1)
            self.assertEqual(row[1], 321)

    def test_run_artifacts_and_pending_event_fetch_are_available_for_replay(self) -> None:
        with TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite"
            initialize_event_store(db_path)
            upsert_normalized_events(
                db_path,
                [
                    {
                        "event_id": "evt-1",
                        "dedupe_key": "evt-1",
                        "event_type": "table_empty",
                        "relative_timestamp_sec": 10.0,
                        "source_run_id": "run-1",
                    },
                    {
                        "event_id": "evt-2",
                        "dedupe_key": "evt-2",
                        "event_type": "table_occupied",
                        "relative_timestamp_sec": 15.0,
                        "source_run_id": "run-1",
                    },
                ],
            )
            upsert_run_artifacts(
                db_path,
                "run-1",
                {
                    "summary": Path(temp_dir) / "summary.txt",
                    "problem_frame": Path(temp_dir) / "problem.jpg",
                },
            )
            record_pyrus_sync_results(
                db_path,
                [PyrusSyncResult(event_id="evt-2", synced=True, task_id=50)],
            )

            pending = fetch_pending_pyrus_events(db_path, event_types=("table_empty", "table_occupied"))
            artifacts = get_run_artifacts(db_path, "run-1")

            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["event_id"], "evt-1")
            self.assertIn("summary", artifacts)
            self.assertTrue(str(artifacts["summary"]).endswith("summary.txt"))


if __name__ == "__main__":
    unittest.main()
