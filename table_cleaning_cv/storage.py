from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .integrations.pyrus.service import PyrusSyncResult
from .utils import ensure_parent


SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS normalized_events (
        event_id TEXT PRIMARY KEY,
        dedupe_key TEXT NOT NULL,
        event_type TEXT NOT NULL,
        deployment_id TEXT,
        restaurant_id TEXT,
        camera_id TEXT,
        table_id TEXT,
        relative_timestamp_sec REAL,
        source_run_id TEXT,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pyrus_sync_log (
        event_id TEXT PRIMARY KEY,
        synced INTEGER NOT NULL,
        task_id INTEGER,
        skipped_reason TEXT,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(event_id) REFERENCES normalized_events(event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run_artifacts (
        source_run_id TEXT NOT NULL,
        artifact_name TEXT NOT NULL,
        artifact_path TEXT NOT NULL,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(source_run_id, artifact_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS worker_heartbeats (
        heartbeat_id INTEGER PRIMARY KEY AUTOINCREMENT,
        worker_name TEXT NOT NULL,
        deployment_id TEXT,
        camera_id TEXT,
        source_kind TEXT,
        source_ref TEXT,
        status TEXT NOT NULL,
        frames_seen INTEGER NOT NULL,
        emitted_events INTEGER NOT NULL,
        reconnect_count INTEGER NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
)


def _connect(path: Path) -> sqlite3.Connection:
    ensure_parent(path)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_event_store(path: Path) -> None:
    connection = _connect(path)
    try:
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)
        connection.commit()
    finally:
        connection.close()


def upsert_normalized_events(path: Path, events: Iterable[Dict[str, object]]) -> None:
    connection = _connect(path)
    try:
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)

        for event in events:
            connection.execute(
                """
                INSERT INTO normalized_events (
                    event_id,
                    dedupe_key,
                    event_type,
                    deployment_id,
                    restaurant_id,
                    camera_id,
                    table_id,
                    relative_timestamp_sec,
                    source_run_id,
                    payload_json,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(event_id) DO UPDATE SET
                    dedupe_key=excluded.dedupe_key,
                    event_type=excluded.event_type,
                    deployment_id=excluded.deployment_id,
                    restaurant_id=excluded.restaurant_id,
                    camera_id=excluded.camera_id,
                    table_id=excluded.table_id,
                    relative_timestamp_sec=excluded.relative_timestamp_sec,
                    source_run_id=excluded.source_run_id,
                    payload_json=excluded.payload_json,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    str(event.get("event_id") or ""),
                    str(event.get("dedupe_key") or ""),
                    str(event.get("event_type") or ""),
                    event.get("deployment_id"),
                    event.get("restaurant_id"),
                    event.get("camera_id"),
                    event.get("table_id"),
                    float(event.get("relative_timestamp_sec") or 0.0),
                    event.get("source_run_id"),
                    json.dumps(event, ensure_ascii=False, sort_keys=True),
                ),
            )
        connection.commit()
    finally:
        connection.close()


def record_pyrus_sync_results(path: Path, results: Iterable[PyrusSyncResult]) -> None:
    connection = _connect(path)
    try:
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)

        for result in results:
            connection.execute(
                """
                INSERT INTO pyrus_sync_log (
                    event_id,
                    synced,
                    task_id,
                    skipped_reason,
                    updated_at
                ) VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(event_id) DO UPDATE SET
                    synced=excluded.synced,
                    task_id=excluded.task_id,
                    skipped_reason=excluded.skipped_reason,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    result.event_id,
                    1 if result.synced else 0,
                    result.task_id,
                    result.skipped_reason,
                ),
            )
        connection.commit()
    finally:
        connection.close()


def upsert_run_artifacts(path: Path, source_run_id: str, artifact_paths: Dict[str, Path]) -> None:
    connection = _connect(path)
    try:
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)

        for artifact_name, artifact_path in artifact_paths.items():
            connection.execute(
                """
                INSERT INTO run_artifacts (
                    source_run_id,
                    artifact_name,
                    artifact_path,
                    updated_at
                ) VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(source_run_id, artifact_name) DO UPDATE SET
                    artifact_path=excluded.artifact_path,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    source_run_id,
                    artifact_name,
                    str(artifact_path),
                ),
            )
        connection.commit()
    finally:
        connection.close()


def get_run_artifacts(path: Path, source_run_id: str) -> Dict[str, Path]:
    initialize_event_store(path)
    connection = _connect(path)
    try:
        rows = connection.execute(
            """
            SELECT artifact_name, artifact_path
            FROM run_artifacts
            WHERE source_run_id = ?
            """,
            (source_run_id,),
        ).fetchall()
    finally:
        connection.close()

    return {str(row[0]): Path(str(row[1])) for row in rows}


def fetch_pending_pyrus_events(
    path: Path,
    limit: Optional[int] = None,
    event_types: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    initialize_event_store(path)
    connection = _connect(path)
    try:
        sql = """
            SELECT e.payload_json
            FROM normalized_events e
            LEFT JOIN pyrus_sync_log s ON s.event_id = e.event_id
            WHERE COALESCE(s.synced, 0) = 0
        """
        params: List[object] = []
        if event_types:
            placeholders = ", ".join("?" for _ in event_types)
            sql += " AND e.event_type IN ({0})".format(placeholders)
            params.extend(list(event_types))
        sql += " ORDER BY e.relative_timestamp_sec ASC, e.created_at ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = connection.execute(sql, params).fetchall()
    finally:
        connection.close()

    return [json.loads(str(row[0])) for row in rows]


def record_worker_heartbeat(path: Path, heartbeat: Dict[str, object]) -> None:
    connection = _connect(path)
    try:
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)

        connection.execute(
            """
            INSERT INTO worker_heartbeats (
                worker_name,
                deployment_id,
                camera_id,
                source_kind,
                source_ref,
                status,
                frames_seen,
                emitted_events,
                reconnect_count,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(heartbeat.get("worker_name") or ""),
                heartbeat.get("deployment_id"),
                heartbeat.get("camera_id"),
                heartbeat.get("source_kind"),
                heartbeat.get("source_ref"),
                str(heartbeat.get("status") or ""),
                int(heartbeat.get("frames_seen") or 0),
                int(heartbeat.get("emitted_events") or 0),
                int(heartbeat.get("reconnect_count") or 0),
                json.dumps(heartbeat, ensure_ascii=False, sort_keys=True),
            ),
        )
        connection.commit()
    finally:
        connection.close()
