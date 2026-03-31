from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional

from .config import load_app_config
from .event_artifacts import artifact_paths_from_event
from .integrations.pyrus.client import PyrusClient
from .integrations.pyrus.service import PyrusSyncResult, PyrusSyncService
from .storage import fetch_pending_pyrus_events, get_run_artifacts, record_pyrus_sync_results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay unsynced normalized events from SQLite into Pyrus.")
    parser.add_argument("--config", required=True, help="Path to TOML runtime config with [pyrus] settings.")
    parser.add_argument(
        "--event-db",
        default="artifacts/event_store.sqlite",
        help="Path to the SQLite event store that contains normalized events and sync state.",
    )
    parser.add_argument("--limit", type=int, help="Optional cap on how many pending events to replay.")
    parser.add_argument(
        "--event-type",
        action="append",
        dest="event_types",
        help="Optional event type filter. Can be passed multiple times.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the events that would be replayed without calling Pyrus.",
    )
    return parser


def replay_unsynced_events(
    *,
    config_path: str,
    event_db_path: str,
    limit: Optional[int] = None,
    event_types: Optional[Iterable[str]] = None,
    dry_run: bool = False,
    client: Optional[PyrusClient] = None,
) -> List[PyrusSyncResult]:
    app_config = load_app_config(config_path)
    if app_config is None:
        raise ValueError("A valid TOML config is required for Pyrus replay.")

    pending_events = fetch_pending_pyrus_events(Path(event_db_path), limit=limit, event_types=tuple(event_types or ()))
    if dry_run:
        return [
            PyrusSyncResult(
                event_id=str(event.get("event_id") or ""),
                synced=False,
                skipped_reason="dry_run",
            )
            for event in pending_events
        ]

    if not app_config.pyrus.enabled:
        raise ValueError("Pyrus replay requested, but [pyrus].enabled is false in the provided config.")

    sync_client = client or PyrusClient(app_config.pyrus)
    service = PyrusSyncService(sync_client, app_config.pyrus)
    results: List[PyrusSyncResult] = []

    for event in pending_events:
        source_run_id = str(event.get("source_run_id") or "")
        artifacts = get_run_artifacts(Path(event_db_path), source_run_id) if source_run_id else {}
        artifacts.update(artifact_paths_from_event(event))
        results.append(service.sync_event(event, artifact_paths=artifacts))

    if results:
        record_pyrus_sync_results(Path(event_db_path), results)
    return results


def main() -> None:
    args = build_arg_parser().parse_args()
    results = replay_unsynced_events(
        config_path=args.config,
        event_db_path=args.event_db,
        limit=args.limit,
        event_types=args.event_types,
        dry_run=args.dry_run,
    )

    print("Replay candidate count: {0}".format(len(results)))
    for result in results:
        if result.synced:
            print("synced event_id={0} task_id={1}".format(result.event_id, result.task_id))
        else:
            print("skipped event_id={0} reason={1}".format(result.event_id, result.skipped_reason))


if __name__ == "__main__":
    main()
