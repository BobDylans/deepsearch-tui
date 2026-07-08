from __future__ import annotations

"""项目类型别名。

复用 family-agent 的 AgentType 定义。
"""

from typing import TypeAlias

from langchain.agents.middleware import AgentState
from langgraph.graph.state import CompiledStateGraph

# Agent 类型：create_agent 返回的 CompiledStateGraph
# state_schema 是 AgentState 的子类（如 DeepSearchState）
AgentType: TypeAlias = CompiledStateGraph
