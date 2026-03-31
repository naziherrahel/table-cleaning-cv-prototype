from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ...config import PyrusConfig
from ...utils import table_label


OPERATOR_EVENT_LABELS_RU = {
    "table_empty": "Столик освободился",
    "table_occupied": "Столик занят",
    "approach_after_empty": "Гость подошел к столику",
}

OPERATOR_SIGNAL_LABELS_RU = {
    "tracked_presence": "Подтверждено",
    "soft_track_hold": "Подтверждено по треку",
    "occlusion_hold": "Подтверждено при кратком перекрытии",
    "candidate_track": "Требует проверки",
    "edge_touch": "На границе зоны",
    "none": "Нет сигнала",
}

OPERATOR_STATE_LABELS_RU = {
    "empty": "Свободен",
    "occupied": "Занят",
    "unknown": "Неизвестно",
}


def event_label_operator_ru(event_type: str) -> str:
    return OPERATOR_EVENT_LABELS_RU.get(event_type, event_type)


def signal_label_operator_ru(signal_label: str) -> str:
    return OPERATOR_SIGNAL_LABELS_RU.get(signal_label, signal_label)


def state_label_operator_ru(state: str) -> str:
    return OPERATOR_STATE_LABELS_RU.get(state, state)


def build_recommended_action_ru(event: Dict[str, Any]) -> str:
    event_type = str(event.get("event_type") or "")
    if event_type == "table_empty":
        return "Проверьте и уберите столик."
    if event_type == "approach_after_empty":
        return "Проверьте, что столик готов для гостя."
    if event_type == "table_occupied":
        return "Действие не требуется."
    return "Проверьте ситуацию на месте."


def flatten_normalized_event(event: Dict[str, Any]) -> Dict[str, Any]:
    roi = event.get("roi") or {}
    flattened = dict(event)
    flattened["roi_x"] = roi.get("x")
    flattened["roi_y"] = roi.get("y")
    flattened["roi_w"] = roi.get("w")
    flattened["roi_h"] = roi.get("h")
    flattened["event_type_ru"] = event_label_operator_ru(str(event.get("event_type") or ""))
    flattened["signal_label_ru"] = signal_label_operator_ru(str(event.get("signal_label") or "none"))
    flattened["state_ru"] = state_label_operator_ru(str(event.get("state") or "unknown"))
    flattened["table_label_ru"] = table_label(str(event.get("table_id") or ""))
    flattened["recommended_action_ru"] = build_recommended_action_ru(event)
    flattened["status_choice_new"] = {"choice_ids": [1]}
    flattened["status_label_ru"] = "Новое"
    flattened["machine_summary"] = build_machine_summary(event)
    flattened["machine_summary_ru"] = build_machine_summary_ru(flattened)
    return flattened


def _flatten_with_attachments(
    event: Dict[str, Any],
    attachment_guids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    flattened = flatten_normalized_event(event)
    guid_list = [str(guid) for guid in (attachment_guids or []) if guid]
    flattened["attachment_guids"] = guid_list
    flattened["attachment_objects"] = [{"guid": guid} for guid in guid_list]
    return flattened


def build_machine_summary(event: Dict[str, Any]) -> str:
    return "\n".join(
        [
            "CV event summary",
            "event_type={0}".format(event.get("event_type", "")),
            "restaurant={0}".format(event.get("restaurant_name") or event.get("restaurant_id") or "unknown"),
            "camera={0}".format(event.get("camera_id") or "unknown"),
            "table={0}".format(event.get("table_id") or "unknown"),
            "relative_time={0}".format(event.get("relative_timestamp_hhmmss") or event.get("relative_timestamp_sec")),
            "people_in_roi={0}".format(event.get("people_in_roi")),
            "signal={0}".format(event.get("signal_label") or "none"),
            "run_id={0}".format(event.get("source_run_id") or ""),
            "event_id={0}".format(event.get("event_id") or ""),
        ]
    )


def build_machine_summary_ru(event: Dict[str, Any]) -> str:
    return "\n".join(
        [
            "Сводка CV-события",
            "Событие: {0}".format(event.get("event_type_ru") or ""),
            "Ресторан: {0}".format(event.get("restaurant_name") or event.get("restaurant_id") or "неизвестно"),
            "Камера: {0}".format(event.get("camera_id") or "неизвестно"),
            "Столик: {0}".format(event.get("table_label_ru") or "Стол"),
            "Время: {0}".format(event.get("relative_timestamp_hhmmss") or event.get("relative_timestamp_sec")),
            "Людей в зоне: {0}".format(event.get("people_in_roi")),
            "Сигнал CV: {0}".format(event.get("signal_label_ru") or "Нет сигнала"),
            "Рекомендация: {0}".format(event.get("recommended_action_ru") or ""),
            "Статус: {0}".format(event.get("status_label_ru") or ""),
            "ID события: {0}".format(event.get("event_id") or ""),
        ]
    )


def _serialize_field_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, dict)):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _build_field_selector(field_selector: str) -> Dict[str, Any]:
    if field_selector.startswith("name:"):
        return {"name": field_selector.split(":", 1)[1]}
    if field_selector.startswith("id:"):
        return {"id": int(field_selector.split(":", 1)[1])}
    if field_selector.startswith("code:"):
        return {"code": field_selector.split(":", 1)[1]}
    return {"code": field_selector}


def build_pyrus_form_fields(
    event: Dict[str, Any],
    pyrus_config: PyrusConfig,
    *,
    attachment_guids: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    flattened = _flatten_with_attachments(event, attachment_guids=attachment_guids)
    fields: List[Dict[str, Any]] = []

    for field_code, source_key in pyrus_config.field_map.items():
        fields.append(
            {
                **_build_field_selector(field_code),
                "value": _serialize_field_value(flattened.get(source_key)),
            }
        )

    return fields


def render_comment(event: Dict[str, Any], template: Optional[str]) -> str:
    flattened = flatten_normalized_event(event)
    if template:
        return template.format(**{key: "" if value is None else value for key, value in flattened.items()})
    return flattened["machine_summary"]


def build_pyrus_task_payload(
    event: Dict[str, Any],
    pyrus_config: PyrusConfig,
    attachment_guids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    if pyrus_config.form_id is None:
        raise ValueError("Pyrus form_id is required to build a task payload.")

    payload: Dict[str, Any] = {
        "form_id": pyrus_config.form_id,
        "fields": build_pyrus_form_fields(event, pyrus_config, attachment_guids=attachment_guids),
        "text": render_comment(event, pyrus_config.comment_template),
    }
    guids = [guid for guid in (attachment_guids or []) if guid]
    uses_file_field = any(source_key in {"attachment_guids", "attachment_objects"} for source_key in pyrus_config.field_map.values())
    if guids and not uses_file_field:
        payload["attachments"] = guids
    return payload


def select_attachment_paths(
    artifact_paths: Dict[str, Path],
    pyrus_config: PyrusConfig,
) -> List[Path]:
    selected: List[Path] = []
    for artifact_name in pyrus_config.attachment_artifacts:
        path = artifact_paths.get(artifact_name)
        if path is not None and path.exists():
            selected.append(path)
    return selected
