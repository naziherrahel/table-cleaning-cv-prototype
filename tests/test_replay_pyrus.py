from __future__ import annotations

import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from table_cleaning_cv.integrations.pyrus.client import PyrusClient
from table_cleaning_cv.replay_pyrus import replay_unsynced_events
from table_cleaning_cv.storage import initialize_event_store, upsert_normalized_events, upsert_run_artifacts


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json, timeout))
        return FakeResponse(
            {
                "access_token": "token-123",
                "api_url": "https://api.pyrus.com/v4/",
                "files_url": "https://files.pyrus.com/",
            }
        )

    def request(self, method, url, json=None, files=None, headers=None, timeout=None):
        self.calls.append((method, url, json, files, headers, timeout))
        if url.endswith("tasks"):
            return FakeResponse({"task": {"id": 321}})
        if "files/upload" in url:
            return FakeResponse({"guid": "file-guid-1"})
        return FakeResponse({})


class ReplayPyrusTests(unittest.TestCase):
    def test_replay_dry_run_lists_pending_events_without_syncing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            config_path = base / "runtime.toml"
            db_path = base / "events.sqlite"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    table_id = "1"

                    [pyrus]
                    enabled = true
                    form_id = 77
                    bot_login_env = "PYRUS_BOT_LOGIN"
                    bot_key_env = "PYRUS_SECURITY_KEY"

                    [pyrus.field_map]
                    event_id = "event_id"

                    [[deployments]]
                    id = "demo"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )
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

            results = replay_unsynced_events(
                config_path=str(config_path),
                event_db_path=str(db_path),
                dry_run=True,
            )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].skipped_reason, "dry_run")

    def test_replay_syncs_pending_events_and_records_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            config_path = base / "runtime.toml"
            db_path = base / "events.sqlite"
            summary_path = base / "summary.txt"
            summary_path.write_text("demo", encoding="utf-8")
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    table_id = "1"

                    [pyrus]
                    enabled = true
                    form_id = 77
                    bot_login_env = "PYRUS_BOT_LOGIN"
                    bot_key_env = "PYRUS_SECURITY_KEY"
                    attachment_artifacts = ["summary"]

                    [pyrus.field_map]
                    event_id = "event_id"
                    event_type = "event_type"

                    [[deployments]]
                    id = "demo"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )
            initialize_event_store(db_path)
            upsert_normalized_events(
                db_path,
                [
                    {
                        "event_id": "evt-1",
                        "dedupe_key": "evt-1",
                        "event_type": "table_empty",
                        "table_id": "1",
                        "relative_timestamp_hhmmss": "00:00:10.000",
                        "relative_timestamp_sec": 10.0,
                        "source_run_id": "run-1",
                    }
                ],
            )
            upsert_run_artifacts(
                db_path,
                "run-1",
                {
                    "summary": summary_path,
                },
            )

            os.environ["PYRUS_BOT_LOGIN"] = "bot@example.com"
            os.environ["PYRUS_SECURITY_KEY"] = "secret"
            try:
                fake_client = PyrusClient(
                    load_config_for_test(config_path),
                    session=FakeSession(),
                )
                results = replay_unsynced_events(
                    config_path=str(config_path),
                    event_db_path=str(db_path),
                    client=fake_client,
                )
            finally:
                os.environ.pop("PYRUS_BOT_LOGIN", None)
                os.environ.pop("PYRUS_SECURITY_KEY", None)

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].synced)
            self.assertEqual(results[0].task_id, 321)

    def test_replay_uses_event_specific_artifact_refs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            config_path = base / "runtime.toml"
            db_path = base / "events.sqlite"
            snapshot_path = base / "event.jpg"
            snapshot_path.write_bytes(b"snapshot")
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    table_id = "1"

                    [pyrus]
                    enabled = true
                    form_id = 77
                    bot_login_env = "PYRUS_BOT_LOGIN"
                    bot_key_env = "PYRUS_SECURITY_KEY"
                    attachment_artifacts = ["event_snapshot"]

                    [pyrus.field_map]
                    event_id = "event_id"

                    [[deployments]]
                    id = "demo"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )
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
                        "artifact_refs": {"event_snapshot": str(snapshot_path)},
                    }
                ],
            )

            os.environ["PYRUS_BOT_LOGIN"] = "bot@example.com"
            os.environ["PYRUS_SECURITY_KEY"] = "secret"
            try:
                fake_client = PyrusClient(load_config_for_test(config_path), session=FakeSession())
                results = replay_unsynced_events(
                    config_path=str(config_path),
                    event_db_path=str(db_path),
                    client=fake_client,
                )
            finally:
                os.environ.pop("PYRUS_BOT_LOGIN", None)
                os.environ.pop("PYRUS_SECURITY_KEY", None)

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].synced)


def load_config_for_test(config_path: Path):
    from table_cleaning_cv.config import load_app_config

    return load_app_config(str(config_path)).pyrus


if __name__ == "__main__":
    unittest.main()
