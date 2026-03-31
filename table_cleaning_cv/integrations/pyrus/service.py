from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

from ...config import PyrusConfig
from .client import PyrusClient
from .mapping import build_pyrus_task_payload, select_attachment_paths


@dataclass(frozen=True)
class PyrusSyncResult:
    event_id: str
    synced: bool
    task_id: Optional[int] = None
    skipped_reason: Optional[str] = None


class PyrusSyncService:
    def __init__(self, client: PyrusClient, pyrus_config: PyrusConfig) -> None:
        self.client = client
        self.pyrus_config = pyrus_config

    def should_sync_event(self, event: Dict[str, object]) -> bool:
        if not self.pyrus_config.enabled:
            return False
        if not self.pyrus_config.event_types:
            return True
        return str(event.get("event_type")) in self.pyrus_config.event_types

    def _sync_error_reason(self, exc: Exception) -> str:
        return "sync_error:{0}".format(exc.__class__.__name__)

    def sync_event(self, event: Dict[str, object], artifact_paths: Dict[str, Path]) -> PyrusSyncResult:
        event_id = str(event.get("event_id") or "")
        if not self.should_sync_event(event):
            return PyrusSyncResult(event_id=event_id, synced=False, skipped_reason="event_type_not_enabled")

        try:
            attachments = [self.client.upload_file(path) for path in select_attachment_paths(artifact_paths, self.pyrus_config)]
            payload = build_pyrus_task_payload(event, self.pyrus_config, attachment_guids=attachments)
            response = self.client.create_form_task(payload)
        except Exception as exc:
            return PyrusSyncResult(
                event_id=event_id,
                synced=False,
                skipped_reason=self._sync_error_reason(exc),
            )

        task_id = response.get("task", {}).get("id") or response.get("task_id") or response.get("id")
        return PyrusSyncResult(event_id=event_id, synced=True, task_id=int(task_id) if task_id is not None else None)


def sync_events_if_enabled(
    pyrus_config: PyrusConfig,
    events: Iterable[Dict[str, object]],
    artifact_paths: Dict[str, Path],
    artifact_paths_by_event_id: Optional[Mapping[str, Dict[str, Path]]] = None,
) -> List[PyrusSyncResult]:
    if not pyrus_config.enabled:
        return []

    client = PyrusClient(pyrus_config)
    service = PyrusSyncService(client, pyrus_config)
    results: List[PyrusSyncResult] = []
    for event in events:
        event_id = str(event.get("event_id") or "")
        merged_artifacts = dict(artifact_paths)
        if artifact_paths_by_event_id and event_id in artifact_paths_by_event_id:
            merged_artifacts.update(artifact_paths_by_event_id[event_id])
        results.append(service.sync_event(event, merged_artifacts))
    return results
