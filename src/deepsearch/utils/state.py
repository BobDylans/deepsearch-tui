from __future__ import annotations

"""DeepSearch agent 全项目统一 state schema。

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
    """检索 agent 通用 state 基类。"""

    # UI 消息通道（custom events / interrupt）
    ui: list[Any] = []


class DeepSearchState(AgentState):
    """深度检索 agent 全项目统一 state。

    检索字段：
    - rag_context_text: context_loader 预取的检索结果文本（注入 prompt）
    - rag_documents: 检索结果详情（含 source/score/metadata）
    - search_query: 当前检索查询（可能经 LLM 改写）
    - conversation_memory_text: 滑动窗口 + 摘要的对话历史文本
    - collections_metadata: 可用知识库列表
    """

    # 消息列表（LangGraph 标准 messages reducer）
    messages: Annotated[list[AnyMessage], add_messages] = []

    # --- 检索结果 ---
    rag_context_text: str = ""
    rag_documents: list[dict[str, Any]] = []
    search_query: str = ""

    # --- 对话记忆 ---
    conversation_memory_text: str = ""

    # --- 知识库元数据 ---
    collections_metadata: list[dict[str, Any]] = []

    # --- 运行时标识 ---
    thread_id: str = ""
    run_id: str = ""


# 类型收口给 create_agent / StateGraph 使用
DeepSearchStateSchema = cast(type[LangChainAgentState], DeepSearchState)
