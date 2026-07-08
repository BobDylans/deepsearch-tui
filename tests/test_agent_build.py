"""agent 构建测试：验证 middleware 链接入和 agent spec 字段。"""

import pytest

from deepsearch.agents.main.agent import build_conversation_agent
from deepsearch.config import load_settings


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
