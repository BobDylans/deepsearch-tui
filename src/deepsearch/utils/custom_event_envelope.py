from __future__ import annotations

"""自定义 SSE event 的公共 envelope builder。

不理解具体业务，只负责固定顶层字段 + 隔离可变引用。
analytics / thinking 复用同一套骨架。
"""

from datetime import datetime, timezone
from typing import Any, Mapping


def _utc_now_iso() -> str:
    """生成 UTC ISO8601 时间戳，时区后缀固定为 Z。"""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _dict_copy(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """把 mapping 归一化为普通 dict，隔离可变引用。"""
    if not isinstance(value, Mapping):
        return {}
    return dict(value)


def build_custom_event_envelope(
    *,
    event_type: str,
    schema_version: str,
    event_name: str,
    context: Mapping[str, Any] | None,
    subject: Mapping[str, Any] | None,
    business: Mapping[str, Any] | None,
    payload: Mapping[str, Any] | None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """构建自定义 SSE 事件的共享 envelope。"""
    return {
        "type": event_type,
        "schema_version": schema_version,
        "event_name": event_name,
        "emitted_at": _utc_now_iso(),
        "tags": list(tags or []),
        "context": _dict_copy(context),
        "subject": _dict_copy(subject),
        "business": _dict_copy(business),
        "payload": _dict_copy(payload),
    }