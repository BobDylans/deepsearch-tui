from __future__ import annotations

"""OutputLoggingMiddleware 精简版。

只记录扁平 structlog 日志（tool_input / tool_output），
不发 custom event，不承担 telemetry contract。
"""

from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity

logger = get_logger(__name__)

_PREVIEW_LIMIT = 300
_ARG_VALUE_LIMIT = 80


def _truncate_preview(value: Any, limit: int = _PREVIEW_LIMIT) -> str:
    s = str(value) if not isinstance(value, str) else value
    return s[:limit] + ("..." if len(s) > limit else "")


class OutputLoggingMiddleware(AgentMiddleware):
    """扁平 structlog 日志：tool_input / tool_output。"""

    def __init__(
        self,
        *,
        identity: EventIdentity,
        log_system_prompt_debug: bool = False,
    ) -> None:
        super().__init__()
        self._identity = identity
        self._log_system_prompt_debug = log_system_prompt_debug

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        args = tool_call.get("args", {})

        logger.info(
            "tool_input",
            agent_name=self._identity.agent_name,
            tool_name=tool_name,
            arg_keys=sorted((args or {}).keys()),
            arg_preview=_truncate_preview(
                ", ".join(f"{k}={_truncate_preview(v, _ARG_VALUE_LIMIT)}" for k, v in (args or {}).items())
            ),
        )

        try:
            result = await handler(request)
        except Exception as exc:
            logger.info(
                "tool_output",
                agent_name=self._identity.agent_name,
                tool_name=tool_name,
                result_type="error",
                error_type=type(exc).__name__,
                error=_truncate_preview(exc),
            )
            raise

        logger.info(
            "tool_output",
            agent_name=self._identity.agent_name,
            tool_name=tool_name,
            result_type=type(result).__name__.lower() if result is not None else "empty",
            result_preview=_truncate_preview(result),
        )
        return result
