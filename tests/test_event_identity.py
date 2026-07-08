"""EventIdentity + build_subject 测试。"""

from deepsearch.middleware.event_identity import (
    AgentRole,
    EventIdentity,
    build_subject,
)
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def test_identity_from_spec():
    """从 agent_spec 推导 agent_name / domain / graph_scope。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    assert identity.agent_name == "deepsearch_main"
    assert identity.domain == "search"
    assert identity.graph_scope == "main"
    assert identity.agent_role == "main"


def test_identity_with_overrides():
    """override 字段优先于 spec 推导。"""
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_spec=MAIN_AGENT_SPEC,
        agent_name_override="custom_name",
        domain_override="custom_domain",
    )
    assert identity.agent_name == "custom_name"
    assert identity.domain == "custom_domain"


def test_identity_without_spec():
    """无 spec 时用 override 字段。"""
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_name_override="my_agent",
        domain_override="my_domain",
        graph_scope_override="my_scope",
    )
    assert identity.agent_name == "my_agent"
    assert identity.domain == "my_domain"
    assert identity.graph_scope == "my_scope"


def test_build_subject():
    """build_subject 生成完整 subject dict。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    subject = build_subject(identity)
    assert subject["producer_type"] == "middleware"
    assert subject["component_type"] == "agent"
    assert subject["agent_name"] == "deepsearch_main"
    assert subject["agent_role"] == "main"
    assert subject["domain"] == "search"


def test_build_subject_with_overrides():
    """build_subject 的 override 参数优先。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    subject = build_subject(
        identity,
        component_type="tool",
        component_name="vector_search",
    )
    assert subject["component_type"] == "tool"
    assert subject["component_name"] == "vector_search"
    assert subject["agent_name"] == "deepsearch_main"  # 仍来自 identity