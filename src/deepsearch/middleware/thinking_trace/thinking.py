from __future__ import annotations

"""ThinkingMiddleware 精简版。

family-agent 的 1400 行版本包含大量 need/supply child handoff 逻辑。
deepsearch 只有一个 main agent，去掉所有 child/parent 逻辑，
保留核心：阶段编排 + tool fact entry + 收口。

阶段推进：
- abefore_agent → UNDERSTANDING_QUERY
- awrap_tool_call → 根据 TOOL_PHASE_MAP 推进到 RETRIEVING / ANALYZING
- awrap_model_call after → 无 tool_calls 时推进到 RESPONDING
- aafter_agent → RESPONDING + completed
"""

from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity
from deepsearch.middleware.thinking_trace.thinking_contract import (
    PHASE_TITLES,
    ThinkingPhaseId,
    ThinkingRunStatus,
    ThinkingStepStatus,
    TOOL_PHASE_MAP,
)
from deepsearch.middleware.thinking_trace.thinking_events import emit_thinking_event
from deepsearch.runtime.stream_writer import get_root_stream_writer

logger = get_logger(__name__)


class ThinkingMiddleware(AgentMiddleware):
    """deepsearch 精简版 thinking middleware。

    只负责 main agent 的阶段编排和 custom 事件发送。
    不做 durable UI 卡片推送（只用 custom stream）。
    不做 child handoff（单 agent 不需要）。
    """

    def __init__(
        self,
        *,
        identity: EventIdentity,
        reasoning_trace_enabled: bool = True,
    ) -> None:
        super().__init__()
        self._identity = identity
        self._agent_name = identity.agent_name
        # Placeholder for Phase 3 reasoning content streaming.
        # Currently the middleware only emits phase / entry / completed events,
        # not per-chunk reasoning traces.  The flag is accepted for API
        # compatibility with family-agent but intentionally does not gate any
        # events in this simplified version.
        self._reasoning_trace_enabled = reasoning_trace_enabled
        self._current_phase: str = ThinkingPhaseId.UNDERSTANDING_QUERY.value

    def _subject_overrides(self) -> dict[str, str]:
        return {
            "producer_type": "middleware",
            "component_type": "agent",
            "component_name": self._agent_name,
        }

    def _emit(
        self,
        event_name: str,
        payload: dict[str, Any],
        *,
        runtime: Any | None = None,
    ) -> None:
        """fail-open 发 thinking 事件。

        Middleware must never crash the agent, so all exceptions from the
        event pipeline are caught and logged as warnings.
        """
        try:
            emit_thinking_event(
                event_name,
                payload=payload,
                runtime=runtime,
                tags=[self._agent_name],
                subject=self._identity,
                subject_overrides=self._subject_overrides(),
                business={"scene": "deepsearch"},
                writer=get_root_stream_writer(),
            )
        except Exception:
            logger.warning(
                "thinking_emit_failed",
                event_name=event_name,
                agent_name=self._agent_name,
                exc_info=True,
            )

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """agent 启动：激活 UNDERSTANDING_QUERY 阶段。"""
        self._current_phase = ThinkingPhaseId.UNDERSTANDING_QUERY.value

        self._emit(
            "thinking.phase_started",
            payload={
                "phase_id": ThinkingPhaseId.UNDERSTANDING_QUERY.value,
                "default_title": PHASE_TITLES[ThinkingPhaseId.UNDERSTANDING_QUERY.value],
                "status": ThinkingStepStatus.ACTIVE.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )
        return None

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """模型调用：执行后根据 tool_calls 推进阶段。"""
        response = await handler(request)

        ai_msg = None
        if hasattr(response, "ai_message"):
            ai_msg = response.ai_message
        elif isinstance(response, AIMessage):
            ai_msg = response

        tool_calls = list(ai_msg.tool_calls) if ai_msg and getattr(ai_msg, "tool_calls", None) else []

        if not tool_calls:
            # 先经过 SYNTHESIZING 阶段（从检索/分析进入综合）
            if self._current_phase in (ThinkingPhaseId.RETRIEVING.value, ThinkingPhaseId.ANALYZING.value):
                self._current_phase = ThinkingPhaseId.SYNTHESIZING.value
                self._emit(
                    "thinking.phase_started",
                    payload={
                        "phase_id": ThinkingPhaseId.SYNTHESIZING.value,
                        "status": ThinkingStepStatus.ACTIVE.value,
                        "agent_name": self._agent_name,
                        "source": "middleware",
                    },
                    runtime=getattr(request, "runtime", None),
                )
            # 然后进入 RESPONDING
            self._current_phase = ThinkingPhaseId.RESPONDING.value
            self._emit(
                "thinking.phase_started",
                payload={
                    "phase_id": ThinkingPhaseId.RESPONDING.value,
                    "status": ThinkingStepStatus.ACTIVE.value,
                    "agent_name": self._agent_name,
                    "source": "middleware",
                },
                runtime=getattr(request, "runtime", None),
            )

        return response

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """工具调用：before 发 entry_added，after 推进到 ANALYZING。"""
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        runtime = getattr(request, "runtime", None)

        target_phase = TOOL_PHASE_MAP.get(tool_name, ThinkingPhaseId.ANALYZING.value)
        self._current_phase = target_phase

        self._emit(
            "thinking.phase_started",
            payload={
                "phase_id": target_phase,
                "status": ThinkingStepStatus.ACTIVE.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )

        self._emit(
            "thinking.entry_added",
            payload={
                "phase_id": target_phase,
                "entry": {
                    "entry_id": f"tool:{tool_name}:{tool_call.get('id', '')}",
                    "kind": "fact",
                    "text": f"正在调用工具: {tool_name}",
                    "agent_name": self._agent_name,
                },
            },
            runtime=runtime,
        )

        result = await handler(request)

        # 推进到 ANALYZING 阶段
        self._current_phase = ThinkingPhaseId.ANALYZING.value
        self._emit(
            "thinking.phase_started",
            payload={
                "phase_id": ThinkingPhaseId.ANALYZING.value,
                "status": ThinkingStepStatus.ACTIVE.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )

        self._emit(
            "thinking.entry_added",
            payload={
                "phase_id": ThinkingPhaseId.ANALYZING.value,
                "entry": {
                    "entry_id": f"tool_done:{tool_name}:{tool_call.get('id', '')}",
                    "kind": "fact",
                    "text": f"工具 {tool_name} 执行完成",
                    "agent_name": self._agent_name,
                },
            },
            runtime=runtime,
        )

        return result

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """agent 结束：发 thinking.completed。"""
        self._current_phase = ThinkingPhaseId.RESPONDING.value

        self._emit(
            "thinking.completed",
            payload={
                "phase_id": ThinkingPhaseId.RESPONDING.value,
                "status": ThinkingStepStatus.COMPLETED.value,
                "run_status": ThinkingRunStatus.COMPLETED.value,
                "workflow_status": ThinkingRunStatus.COMPLETED.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )
        return None
