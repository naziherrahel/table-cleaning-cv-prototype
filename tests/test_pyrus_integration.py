from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from table_cleaning_cv.config import PyrusConfig
from table_cleaning_cv.integrations.pyrus.client import PyrusClient
from table_cleaning_cv.integrations.pyrus.mapping import build_pyrus_task_payload
from table_cleaning_cv.integrations.pyrus.service import PyrusSyncService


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


class BrokenRequestSession(FakeSession):
    def request(self, method, url, json=None, files=None, headers=None, timeout=None):
        self.calls.append((method, url, json, files, headers, timeout))
        raise RuntimeError("boom")


def make_pyrus_config(**overrides) -> PyrusConfig:
    payload = {
        "enabled": True,
        "base_url": "https://api.pyrus.com",
        "form_id": 77,
        "bot_login_env": "PYRUS_BOT_LOGIN",
        "bot_key_env": "PYRUS_SECURITY_KEY",
        "max_retries": 2,
        "event_types": ("table_empty",),
        "field_map": {"event_id": "event_id", "table_id": "table_id", "relative_time": "relative_timestamp_hhmmss"},
        "attachment_artifacts": ("problem_frame",),
        "comment_template": "Event {event_type} for table {table_id}",
    }
    payload.update(overrides)
    return PyrusConfig(**payload)


class PyrusIntegrationTests(unittest.TestCase):
    def test_mapping_builds_task_payload_from_normalized_event(self) -> None:
        payload = build_pyrus_task_payload(
            {
                "event_id": "evt-1",
                "event_type": "table_empty",
                "table_id": "5",
                "relative_timestamp_hhmmss": "00:00:12.000",
                "roi": {"x": 1, "y": 2, "w": 3, "h": 4},
            },
            make_pyrus_config(),
            attachment_guids=["guid-1"],
        )

        self.assertEqual(payload["form_id"], 77)
        self.assertEqual(payload["attachments"], ["guid-1"])
        self.assertEqual(payload["text"], "Event table_empty for table 5")
        self.assertEqual(payload["fields"][0]["code"], "event_id")
        self.assertEqual(payload["fields"][0]["value"], "evt-1")

    def test_mapping_supports_name_based_field_selectors(self) -> None:
        payload = build_pyrus_task_payload(
            {
                "event_id": "evt-1",
                "event_type": "table_empty",
                "table_id": "5",
            },
            make_pyrus_config(field_map={"name:event_id": "event_id", "name:table_id": "table_id"}),
        )

        self.assertEqual(payload["fields"][0]["name"], "event_id")
        self.assertEqual(payload["fields"][0]["value"], "evt-1")
        self.assertEqual(payload["fields"][1]["name"], "table_id")

    def test_mapping_supports_id_selectors_and_russian_operator_values(self) -> None:
        payload = build_pyrus_task_payload(
            {
                "event_id": "evt-1",
                "event_type": "approach_after_empty",
                "table_id": "5",
                "signal_label": "soft_track_hold",
            },
            make_pyrus_config(
                field_map={"id:2": "event_type_ru", "id:6": "table_label_ru", "id:10": "signal_label_ru"},
                comment_template="Событие: {event_type_ru}. {table_label_ru}.",
            ),
        )

        self.assertEqual(payload["fields"][0]["id"], 2)
        self.assertEqual(payload["fields"][0]["value"], "Гость подошел к столику")
        self.assertEqual(payload["fields"][1]["value"], "Стол 5")
        self.assertEqual(payload["fields"][2]["value"], "Подтверждено по треку")
        self.assertEqual(payload["text"], "Событие: Гость подошел к столику. Стол 5.")

    def test_mapping_supports_file_field_values_without_top_level_attachments(self) -> None:
        payload = build_pyrus_task_payload(
            {
                "event_id": "evt-1",
                "event_type": "approach_after_empty",
                "table_id": "1",
                "restaurant_name": "Dodo Pizza Demo",
                "relative_timestamp_hhmmss": "00:00:05.000",
            },
            make_pyrus_config(field_map={"id:13": "attachment_objects"}),
            attachment_guids=["guid-1"],
        )

        self.assertEqual(payload["fields"][0]["id"], 13)
        self.assertEqual(payload["fields"][0]["value"], [{"guid": "guid-1"}])
        self.assertNotIn("attachments", payload)

    def test_mapping_supports_multiple_choice_payloads_for_status(self) -> None:
        payload = build_pyrus_task_payload(
            {
                "event_id": "evt-1",
                "event_type": "approach_after_empty",
                "table_id": "1",
                "restaurant_name": "Dodo Pizza Demo",
                "relative_timestamp_hhmmss": "00:00:05.000",
            },
            make_pyrus_config(field_map={"id:16": "status_choice_new", "id:14": "recommended_action_ru"}),
        )

        self.assertEqual(payload["fields"][0]["id"], 16)
        self.assertEqual(payload["fields"][0]["value"], {"choice_ids": [1]})
        self.assertEqual(payload["fields"][1]["value"], "Проверьте, что столик готов для гостя.")

    def test_client_authenticates_and_creates_task(self) -> None:
        fake_session = FakeSession()
        config = make_pyrus_config()
        client = PyrusClient(config, session=fake_session)

        os.environ["PYRUS_BOT_LOGIN"] = "bot@example.com"
        os.environ["PYRUS_SECURITY_KEY"] = "secret"
        try:
            response = client.create_form_task({"form_id": 77, "fields": []})
        finally:
            os.environ.pop("PYRUS_BOT_LOGIN", None)
            os.environ.pop("PYRUS_SECURITY_KEY", None)

        self.assertEqual(response["task"]["id"], 321)
        self.assertEqual(fake_session.calls[0][1], "https://accounts.pyrus.com/api/v4/auth")
        self.assertTrue(str(fake_session.calls[1][1]).endswith("/tasks"))

    def test_service_skips_events_not_in_enabled_event_types(self) -> None:
        fake_session = FakeSession()
        config = make_pyrus_config(event_types=("approach_after_empty",))
        service = PyrusSyncService(PyrusClient(config, session=fake_session), config)

        result = service.sync_event({"event_id": "evt-1", "event_type": "table_empty"}, artifact_paths={})

        self.assertFalse(result.synced)
        self.assertEqual(result.skipped_reason, "event_type_not_enabled")

    def test_service_uploads_selected_attachments(self) -> None:
        fake_session = FakeSession()
        config = make_pyrus_config(event_types=("table_empty",))
        service = PyrusSyncService(PyrusClient(config, session=fake_session), config)

        os.environ["PYRUS_BOT_LOGIN"] = "bot@example.com"
        os.environ["PYRUS_SECURITY_KEY"] = "secret"
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                problem_frame = Path(temp_dir) / "problem.jpg"
                problem_frame.write_bytes(b"abc")
                result = service.sync_event(
                    {
                        "event_id": "evt-1",
                        "event_type": "table_empty",
                        "table_id": "1",
                        "relative_timestamp_hhmmss": "00:00:05.000",
                    },
                    artifact_paths={"problem_frame": problem_frame},
                )
        finally:
            os.environ.pop("PYRUS_BOT_LOGIN", None)
            os.environ.pop("PYRUS_SECURITY_KEY", None)

        self.assertTrue(result.synced)
        self.assertEqual(result.task_id, 321)
        self.assertTrue(any("files/upload" in str(call[1]) for call in fake_session.calls if len(call) > 1))

    def test_service_returns_replayable_failure_when_pyrus_request_raises(self) -> None:
        service = PyrusSyncService(
            PyrusClient(make_pyrus_config(event_types=("table_empty",)), session=BrokenRequestSession()),
            make_pyrus_config(event_types=("table_empty",)),
        )

        os.environ["PYRUS_BOT_LOGIN"] = "bot@example.com"
        os.environ["PYRUS_SECURITY_KEY"] = "secret"
        try:
            result = service.sync_event(
                {
                    "event_id": "evt-1",
                    "event_type": "table_empty",
                    "table_id": "1",
                    "relative_timestamp_hhmmss": "00:00:05.000",
                },
                artifact_paths={},
            )
        finally:
            os.environ.pop("PYRUS_BOT_LOGIN", None)
            os.environ.pop("PYRUS_SECURITY_KEY", None)

        self.assertFalse(result.synced)
        self.assertIsNone(result.task_id)
        self.assertEqual(result.skipped_reason, "sync_error:RuntimeError")


if __name__ == "__main__":
    unittest.main()
