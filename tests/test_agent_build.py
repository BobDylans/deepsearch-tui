"""agent 构建测试：验证 middleware 链接入和 agent spec 字段。"""

import pytest

from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC, MainAgentSpec
from deepsearch.agents.main.agent import build_conversation_agent
from deepsearch.config import load_settings


def test_main_agent_spec_has_phase_titles():
    """MainAgentSpec 包含 phase_titles_by_tool_name 字段。"""
    spec = MAIN_AGENT_SPEC
    assert hasattr(spec, "phase_titles_by_tool_name")
    assert isinstance(spec.phase_titles_by_tool_name, dict)
    assert len(spec.phase_titles_by_tool_name) > 0
    # 已知的工具映射
    assert "vector_search" in spec.phase_titles_by_tool_name
    assert "read_document" in spec.phase_titles_by_tool_name


def test_main_agent_spec_phase_titles_values():
    """phase_titles_by_tool_name 的值是非空字符串。"""
    for tool_name, title in MAIN_AGENT_SPEC.phase_titles_by_tool_name.items():
        assert isinstance(tool_name, str) and tool_name
        assert isinstance(title, str) and title


def test_agent_builds_with_middleware():
    """agent 构建成功，包含 middleware 链。"""
    settings = load_settings()
    agent = build_conversation_agent(settings)
    assert agent is not None

    nodes = list(agent.get_graph().nodes.keys())
    assert "__start__" in nodes
    assert "model" in nodes
    assert "tools" in nodes
    assert "__end__" in nodes
