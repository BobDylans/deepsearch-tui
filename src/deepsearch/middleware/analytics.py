from __future__ import annotations

"""AnalyticsMiddleware 精简版。

family-agent 版本包含 need/supply 字段摘要、Command/UI/interrupt 复杂摘要。
deepsearch 精简版只保留 model/tool telemetry 事件 + 计时。
"""

import time
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity, build_subject
from deepsearch.runtime.stream_writer import get_root_stream_writer
from deepsearch.utils.custom_event_envelope import build_custom_event_envelope

logger = get_logger(__name__)

_TEXT_PREVIEW = 200


def _truncate(text: Any, limit: int = _TEXT_PREVIEW) -> str:
    s = str(text) if not isinstance(text, str) else text
    return s[:limit] + ("..." if len(s) > limit else "")


def _tool_names(tools: list) -> list[str]:
    names = []
    for t in tools or []:
        name = getattr(t, "name", "")
        if not name:
            name = getattr(getattr(t, "tool", None), "name", "")
        if name:
            names.append(name)
    return names


class AnalyticsMiddleware(AgentMiddleware):
    """精简版 analytics：model/tool telemetry 事件 + 计时。"""

    def __init__(self, *, identity: EventIdentity) -> None:
        super().__init__()
        self._identity = identity
        self._agent_name = identity.agent_name
        self._call_count = 0

    def _overrides(self, component_type: str = "agent", component_name: str = "") -> dict[str, str]:
        return {
            "producer_type": "middleware",
            "component_type": component_type,
            "component_name": component_name or self._agent_name,
        }

    def _emit_telemetry(
        self,
        event_scope: str,
        event_phase: str,
        *,
        runtime: Any | None = None,
        input_data: dict | None = None,
        output_data: dict | None = None,
        metrics: dict | None = None,
    ) -> None:
        writer = get_root_stream_writer()
        if writer is None:
            return

        subject = build_subject(self._identity, **self._overrides())
        envelope = build_custom_event_envelope(
            event_type="telemetry",
            schema_version="telemetry_event/v1",
            event_name=f"{event_scope}.{event_phase}",
            context={},
            subject=subject,
            business={"scene": "deepsearch"},
            payload={},
            tags=[self._agent_name],
        )
        envelope["event_scope"] = event_scope
        envelope["event_phase"] = event_phase
        envelope["input"] = input_data or {}
        envelope["output"] = output_data or {}
        envelope["metrics"] = metrics or {}

        try:
            writer(envelope)
        except Exception:
            pass

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        self._call_count += 1
        call_no = self._call_count
        model_name = getattr(getattr(request, "model", None), "name", "unknown")
        runtime = getattr(request, "runtime", None)

        self._emit_telemetry(
            "model", "before",
            runtime=runtime,
            input_data={
                "agent": self._agent_name,
                "model": model_name,
                "llm_call_no": call_no,
                "message_count": len(getattr(request, "messages", [])),
                "available_tools": _tool_names(getattr(request, "tools", [])),
            },
        )

        start = time.monotonic()
        try:
            response = await handler(request)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            self._emit_telemetry(
                "model", "after",
                runtime=runtime,
                output_data={"result_type": "error", "error": _truncate(exc, 200)},
                metrics={"duration_ms": round(elapsed_ms, 1)},
            )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000

        ai_msg = None
        if hasattr(response, "ai_message"):
            ai_msg = response.ai_message
        elif isinstance(response, AIMessage):
            ai_msg = response

        tool_calls = list(ai_msg.tool_calls) if ai_msg and getattr(ai_msg, "tool_calls", None) else []
        text_preview = _truncate(ai_msg.content) if ai_msg else ""

        self._emit_telemetry(
            "model", "after",
            runtime=runtime,
            output_data={
                "message_type": "AIMessage" if ai_msg is not None else "",
                "text_preview": text_preview,
                "tool_calls": [{"name": tc.get("name", ""), "id": tc.get("id", "")} for tc in tool_calls],
                "tool_call_count": len(tool_calls),
            },
            metrics={"duration_ms": round(elapsed_ms, 1), "tool_call_count": len(tool_calls)},
        )
        return response

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        runtime = getattr(request, "runtime", None)
        args = tool_call.get("args", {})

        self._emit_telemetry(
            "tool", "before",
            runtime=runtime,
            input_data={
                "agent": self._agent_name,
                "tool_name": tool_name,
                "tool_call_id": tool_call.get("id", ""),
                "arguments": {k: _truncate(v, 80) for k, v in (args or {}).items()},
            },
        )

        start = time.monotonic()
        try:
            result = await handler(request)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            self._emit_telemetry(
                "tool", "after",
                runtime=runtime,
                output_data={"result_type": "error", "error": _truncate(exc, 200)},
                metrics={"duration_ms": round(elapsed_ms, 1)},
            )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000
        result_preview = _truncate(result)

        self._emit_telemetry(
            "tool", "after",
            runtime=runtime,
            output_data={
                "result_type": type(result).__name__.lower() if result is not None else "empty",
                "result_preview": result_preview,
            },
            metrics={"duration_ms": round(elapsed_ms, 1)},
        )
        return result
