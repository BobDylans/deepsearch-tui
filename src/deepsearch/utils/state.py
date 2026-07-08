from __future__ import annotations

"""DeepSearch agent 全项目统一 state schema。

继承 LangChainAgentState (官方 TypedDict)，用 NotRequired 标注可选字段。
"""

from typing import Annotated, Any

from langchain.agents.middleware import AgentState as LangChainAgentState
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired


class DeepSearchState(LangChainAgentState):
    """深度检索 agent 全项目统一 state。

    检索字段：
    - rag_context_text: context_loader 预取的检索结果文本（注入 prompt）
    - rag_documents: 检索结果详情（含 source/score/metadata）
    - search_query: 当前检索查询（可能经 LLM 改写）
    - conversation_memory_text: 滑动窗口 + 摘要的对话历史文本
    - conversation_summary: 摘要缓存（窗口未滑动时复用）
    - collections_metadata: 可用知识库列表
    """

    # 消息列表（LangGraph 标准 messages reducer）
    messages: Annotated[list[AnyMessage], add_messages] = []

    # --- 检索结果 ---
    rag_context_text: NotRequired[str]
    rag_documents: NotRequired[list[dict[str, Any]]]
    search_query: NotRequired[str]

    # --- 对话记忆 ---
    conversation_memory_text: NotRequired[str]
    conversation_summary: NotRequired[str]

    # --- 知识库元数据 ---
    collections_metadata: NotRequired[list[dict[str, Any]]]

    # --- 运行时标识 ---
    thread_id: NotRequired[str]
    run_id: NotRequired[str]


# 类型收口给 create_agent / StateGraph 使用
DeepSearchStateSchema = DeepSearchState
