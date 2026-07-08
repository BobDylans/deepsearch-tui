from __future__ import annotations

"""Thinking custom-event helper。

复用官方 custom stream 作为 thinking 原始事件通道。
fail-open：找不到 writer 不抛错，返回 False。
"""

from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity, build_subject
from deepsearch.runtime.stream_writer import get_root_stream_writer
from deepsearch.utils.custom_event_envelope import build_custom_event_envelope

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_official_noop_writer(writer: Callable[[Any], None] | None) -> bool:
    """识别 LangGraph 官方注入的 no-op stream writer。"""
    if writer is None:
        return True
    return (
        getattr(writer, "__name__", "") == "_no_op_stream_writer"
        and getattr(writer, "__module__", "").startswith("langgraph.")
    )


def _resolve_writer(
    writer: Callable[[Any], None] | None,
    runtime: Any | None,
) -> Callable[[Any], None] | None:
    """按显式 writer → get_stream_writer() → runtime.stream_writer → root_stream_writer 顺序解析。"""
    if writer is not None:
        return writer

    try:
        from langgraph.config import get_stream_writer

        resolved = get_stream_writer()
    except Exception:
        resolved = None

    if callable(resolved) and not _is_official_noop_writer(resolved):
        return resolved

    runtime_writer = getattr(runtime, "stream_writer", None) if runtime is not None else None
    if callable(runtime_writer) and not _is_official_noop_writer(runtime_writer):
        return runtime_writer

    # 最后 fallback：root stream writer (ContextVar)
    root_writer = get_root_stream_writer()
    if callable(root_writer):
        return root_writer

    logger.warning("thinking_event_writer_missing")
    return None


def _build_context(runtime: Any | None, config: Any | None) -> dict[str, Any]:
    """汇总运行时上下文。"""
    context: dict[str, str] = {
        "thread_id": "",
        "run_id": "",
        "assistant_id": "",
        "graph_id": "",
        "checkpoint_ns": "",
        "tool_call_id": "",
    }
    if runtime is not None:
        execution_info = getattr(runtime, "execution_info", None)
        server_info = getattr(runtime, "server_info", None)
        if execution_info:
            context["thread_id"] = getattr(execution_info, "thread_id", "") or ""
            context["run_id"] = getattr(execution_info, "run_id", "") or ""
            context["checkpoint_ns"] = getattr(execution_info, "checkpoint_ns", "") or ""
        if server_info:
            context["assistant_id"] = getattr(server_info, "assistant_id", "") or ""
            context["graph_id"] = getattr(server_info, "graph_id", "") or ""
        context["tool_call_id"] = getattr(runtime, "tool_call_id", "") or ""

    # 补读 get_config()
    if not context["run_id"] or not context["thread_id"]:
        try:
            from langgraph.config import get_config

            ctx_config = get_config()
        except Exception:
            ctx_config = None

        if isinstance(ctx_config, Mapping):
            configurable = ctx_config.get("configurable")
            if isinstance(configurable, Mapping):
                context["thread_id"] = context["thread_id"] or (configurable.get("thread_id") or "")
                context["run_id"] = context["run_id"] or (configurable.get("run_id") or "")
                context["checkpoint_ns"] = context["checkpoint_ns"] or (configurable.get("checkpoint_ns") or "")

    return context


def emit_thinking_event(
    event_name: str,
    payload: dict[str, Any] | None = None,
    *,
    runtime: Any | None = None,
    config: Any | None = None,
    writer: Callable[[Any], None] | None = None,
    tags: list[str] | None = None,
    subject: EventIdentity | None = None,
    subject_overrides: Mapping[str, str] | None = None,
    business: Mapping[str, Any] | None = None,
) -> bool:
    """发出一条 thinking custom event。

    返回 True 表示找到 writer 并写出，False 表示无可用 writer。
    """
    resolved_writer = _resolve_writer(writer, runtime)
    if resolved_writer is None:
        return False

    subject_dict = (
        build_subject(
            subject,
            producer_type=(subject_overrides or {}).get("producer_type"),
            component_type=(subject_overrides or {}).get("component_type"),
            component_name=(subject_overrides or {}).get("component_name"),
        )
        if subject is not None
        else {}
    )

    event = build_custom_event_envelope(
        event_type="thinking",
        schema_version="thinking_event/v1",
        event_name=event_name,
        context=_build_context(runtime, config),
        subject=subject_dict,
        business=business,
        payload=dict(payload or {}),
        tags=tags,
    )

    logger.debug("thinking_event_emitted", event_name=event_name)
    resolved_writer(event)
    return True