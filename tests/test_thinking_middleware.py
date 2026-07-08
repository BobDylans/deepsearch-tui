from __future__ import annotations

"""ThinkingMiddleware 精简版测试。"""

import pytest
from unittest.mock import MagicMock, patch

from deepsearch.middleware.thinking_trace.thinking import ThinkingMiddleware
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def _make_middleware(captured_events):
    """创建带事件捕获的 ThinkingMiddleware。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)

    def mock_writer(event):
        captured_events.append(event)

    mw = ThinkingMiddleware(identity=identity, reasoning_trace_enabled=False)
    return mw, mock_writer


@pytest.mark.asyncio
async def test_before_agent_emits_phase_started():
    """abefore_agent 激活 UNDERSTANDING_QUERY 阶段。"""
    captured = []
    mw, writer = _make_middleware(captured)

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        await mw.abefore_agent({"messages": []}, runtime=None)

    phase_events = [e for e in captured if e["event_name"] == "thinking.phase_started"]
    assert len(phase_events) == 1
    assert phase_events[0]["payload"]["phase_id"] == "understanding_query"
    assert phase_events[0]["payload"]["status"] == "active"


@pytest.mark.asyncio
async def test_wrap_tool_call_emits_entry_added():
    """awrap_tool_call 发 entry_added 事件。"""
    captured = []
    mw, writer = _make_middleware(captured)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "tool result"

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        result = await mw.awrap_tool_call(request, handler)

    assert result == "tool result"
    entry_events = [e for e in captured if e["event_name"] == "thinking.entry_added"]
    assert len(entry_events) >= 1


@pytest.mark.asyncio
async def test_after_agent_emits_completed():
    """aafter_agent 发 thinking.completed 事件。"""
    captured = []
    mw, writer = _make_middleware(captured)

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        await mw.aafter_agent({"messages": []}, runtime=None)

    completed_events = [e for e in captured if e["event_name"] == "thinking.completed"]
    assert len(completed_events) == 1
    assert completed_events[0]["payload"]["status"] == "completed"
