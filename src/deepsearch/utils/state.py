from __future__ import annotations

"""DeepSearch agent 全项目统一 state schema。

继承链：
  LangChainAgentState (官方 TypedDict)
    └─ AgentState (项目基类 TypedDict)
         └─ DeepSearchState (全项目统一，dict 子类)
"""

from typing import Annotated, Any, cast

from langchain.agents.middleware import AgentState as LangChainAgentState
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(LangChainAgentState):
    """检索 agent 通用 state 基类。"""

    # UI 消息通道（custom events / interrupt）
    ui: list[Any] = []


class DeepSearchState(dict):
    """深度检索 agent 全项目统一 state。

    继承自 dict 而非 LangChainAgentState (TypedDict)，因为 TypedDict 不支持
    默认值初始化。与 LangGraph StateGraph 保持兼容——只需要 __annotations__
    即可被识别为 schema。

    检索字段：
    - rag_context_text: context_loader 预取的检索结果文本（注入 prompt）
    - rag_documents: 检索结果详情（含 source/score/metadata）
    - search_query: 当前检索查询（可能经 LLM 改写）
    - conversation_memory_text: 滑动窗口 + 摘要的对话历史文本
    - collections_metadata: 可用知识库列表
    """

    # 保留 AgentState 的字段
    ui: list[Any] = []

    # 消息列表（LangGraph 标准 messages reducer）
    messages: Annotated[list[AnyMessage], add_messages] = []

    # --- 检索结果 ---
    rag_context_text: str = ""
    rag_documents: list[dict[str, Any]] = []
    search_query: str = ""

    # --- 对话记忆 ---
    conversation_memory_text: str = ""
    # 摘要缓存（窗口未滑动时复用，避免重复调 LLM）
    conversation_summary: str = ""

    # --- 知识库元数据 ---
    collections_metadata: list[dict[str, Any]] = []

    # --- 运行时标识 ---
    thread_id: str = ""
    run_id: str = ""

    def __init__(self, **data: Any) -> None:
        """初始化，从类级 annotation 默认值填充。"""
        for klass in type(self).__mro__:
            ann = klass.__dict__.get("__annotations__", {})
            if not ann:
                continue
            for name, value in klass.__dict__.items():
                if name in ann and not name.startswith("_"):
                    if name not in data and not callable(value):
                        data[name] = value.copy() if isinstance(value, (list, dict)) else value
        super().__init__(**data)

    def __getattribute__(self, name: str) -> Any:
        """支持 dict 键的属性式访问（键优先于类属性）。"""
        try:
            return dict.__getitem__(self, name)
        except KeyError:
            pass
        return dict.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """支持 dict 键的属性式赋值。"""
        self[name] = value


# 类型收口给 create_agent / StateGraph 使用
DeepSearchStateSchema = cast(type[LangChainAgentState], DeepSearchState)