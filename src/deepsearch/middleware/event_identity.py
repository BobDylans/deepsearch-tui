from __future__ import annotations

"""稳定事件身份模型。

让 agent_name / domain / graph_scope 在装配期冻结，
middleware / analytics / thinking 共享同一套身份来源。
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class AgentRole(StrEnum):
    """deepsearch 只有 main agent，不需要 need/supply。"""

    MAIN = "main"


@dataclass(frozen=True)
class EventIdentity:
    """事件身份，在装配期冻结。

    优先从 agent_spec 推导 agent_name/domain/graph_scope。
    override 字段为显式覆写，优先级更高。
    """

    agent_role: AgentRole
    agent_spec: Any | None = None  # MainAgentSpec，用 Any 避免循环导入
    producer_type: str = "middleware"
    component_type: str = "agent"
    component_name_override: str = ""
    agent_name_override: str = ""
    domain_override: str = ""
    graph_scope_override: str = ""

    @property
    def agent_name(self) -> str:
        if self.agent_name_override:
            return self.agent_name_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "agent_name", "")
        return ""

    @property
    def domain(self) -> str:
        if self.domain_override:
            return self.domain_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "domain", "")
        return ""

    @property
    def graph_scope(self) -> str:
        if self.graph_scope_override:
            return self.graph_scope_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "graph_scope", "")
        return "main"

    @property
    def component_name(self) -> str:
        return self.component_name_override or self.agent_name


def build_subject(
    identity: EventIdentity,
    *,
    producer_type: str | None = None,
    component_type: str | None = None,
    component_name: str | None = None,
) -> dict[str, str]:
    """把 identity 转成 subject dict。"""
    return {
        "producer_type": producer_type or identity.producer_type,
        "component_type": component_type or identity.component_type,
        "component_name": component_name or identity.component_name,
        "agent_name": identity.agent_name,
        "agent_role": str(identity.agent_role),
        "domain": identity.domain,
        "graph_scope": identity.graph_scope,
    }