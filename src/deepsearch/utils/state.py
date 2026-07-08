from __future__ import annotations

"""DeepSearch agent 全项目统一 state schema。

复用 family-agent 的 AgentState 基类模式，删除业务字段，新增检索字段。

继承链：
  LangChainAgentState (官方)
    └─ AgentState (项目基类)
         └─ DeepSearchState (全项目统一)
"""

from typing import Annotated, Any, cast

from langchain.agents.middleware import AgentState as LangChainAgentState
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(LangChainAgentState):
    """检索 agent 通用 state 基类。

    复用 family-agent 的 files / ui / jump_to 通用字段。
    """

    # 文件读写通道（DeepAgents backend 使用）
    # files: DeltaChannel  -- 暂不引入，Phase 2 加 backend 时再开

    # UI 消息通道（custom events / interrupt）
    ui: list[Any] = []


class DeepSearchState(AgentState):
    """深度检索 agent 全项目统一 state。

    Phase 1 只包含最小字段，后续 Phase 逐步加：
    - Phase 2: rag_context_text, rag_documents, search_query
    - Phase 5: conversation_memory_text
    """

    # 消息列表（LangGraph 标准 messages reducer）
    messages: Annotated[list[AnyMessage], add_messages] = []

    # 运行时标识
    thread_id: str = ""
    run_id: str = ""


# 类型收口给 create_agent / StateGraph 使用
DeepSearchStateSchema = cast(type[LangChainAgentState], DeepSearchState)
