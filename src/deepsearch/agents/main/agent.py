from __future__ import annotations

"""DeepSearch 主对话 agent 构建器。

复用 family-agent 的模式：
- create_agent + @dynamic_prompt
- middleware 链（Phase 3 会加完整 middleware，Phase 2 先最小化）
"""

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt
from structlog.stdlib import get_logger

from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC
from deepsearch.agents.main.prompt import build_prompt_text
from deepsearch.agents.main.tools import build_conversation_tools
from deepsearch.config import AppSettings, load_settings
from deepsearch.llm import create_main_model
from deepsearch.middleware.analytics import AnalyticsMiddleware
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.middleware.output_logging import OutputLoggingMiddleware
from deepsearch.middleware.thinking_trace.thinking import ThinkingMiddleware
from deepsearch.types import AgentType
from deepsearch.utils.state import DeepSearchStateSchema

logger = get_logger(__name__)


def build_conversation_agent(settings: AppSettings | None = None) -> AgentType:
    """构建主对话 agent。

    Phase 2 最小化版：
    - create_agent + dynamic_prompt
    - 检索工具链
    - 无 middleware（Phase 3 加）

    Args:
        settings: 应用配置。None 时自动加载。

    Returns:
        CompiledStateGraph agent 实例
    """
    if settings is None:
        settings = load_settings()

    # 创建 LLM 模型
    model = create_main_model(settings)

    # 获取工具
    tools = build_conversation_tools()

    @dynamic_prompt
    def conversation_prompt(request) -> str:
        """按当前 graph state 动态注入检索上下文。

        从 state 读取 context_loader 预取的文本（Phase 2 context_loader 还没接入，
        这些字段暂时为空，Phase 3 会填充）。
        """
        return build_prompt_text(
            settings,
            rag_context_text=request.state.get("rag_context_text", ""),
            conversation_memory_text=request.state.get("conversation_memory_text", ""),
            collections_metadata=request.state.get("collections_metadata", []),
        )

    logger.info(
        "deepsearch_agent_built",
        agent_name=MAIN_AGENT_SPEC.agent_name,
        model=settings.model.model,
        tool_count=len(tools),
    )

    # middleware 链（顺序重要：prompt → analytics → logging → thinking）
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_spec=MAIN_AGENT_SPEC,
    )

    middleware = [
        conversation_prompt,                    # @dynamic_prompt
        AnalyticsMiddleware(identity=identity),
        OutputLoggingMiddleware(
            identity=identity,
            log_system_prompt_debug=settings.agent.log_system_prompt_debug,
        ),
        ThinkingMiddleware(
            identity=identity,
            reasoning_trace_enabled=settings.agent.thinking_reasoning_trace_enabled,
        ),
    ]

    return create_agent(
        model=model,
        tools=tools,
        middleware=middleware,
        state_schema=DeepSearchStateSchema,
        name=MAIN_AGENT_SPEC.agent_name,
    )
