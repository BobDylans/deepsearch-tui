"""AnalyticsMiddleware + OutputLoggingMiddleware 测试。"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage

from deepsearch.middleware.analytics import AnalyticsMiddleware
from deepsearch.middleware.output_logging import OutputLoggingMiddleware
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def _make_analytics(captured):
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    mw = AnalyticsMiddleware(identity=identity)
    return mw, lambda e: captured.append(e)


@pytest.mark.asyncio
async def test_analytics_wrap_model_call():
    """awrap_model_call 发 model.before + model.after 事件。"""
    captured = []
    mw, writer = _make_analytics(captured)

    request = MagicMock()
    request.model = MagicMock()
    request.model.name = "qwen-test"
    request.messages = []
    request.system_message = None
    request.state = {"messages": []}
    request.tools = []
    request.runtime = None

    async def handler(req):
        return AIMessage(content="test response")

    with patch("deepsearch.middleware.analytics.get_root_stream_writer", return_value=writer):
        await mw.awrap_model_call(request, handler)

    before = [e for e in captured if e.get("event_name") == "model.before"]
    after = [e for e in captured if e.get("event_name") == "model.after"]
    assert len(before) == 1
    assert len(after) == 1
    assert after[0]["output"]["message_type"] == "AIMessage"


@pytest.mark.asyncio
async def test_analytics_wrap_tool_call():
    """awrap_tool_call 发 tool.before + tool.after 事件。"""
    captured = []
    mw, writer = _make_analytics(captured)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "result text"

    with patch("deepsearch.middleware.analytics.get_root_stream_writer", return_value=writer):
        await mw.awrap_tool_call(request, handler)

    before = [e for e in captured if e.get("event_name") == "tool.before"]
    after = [e for e in captured if e.get("event_name") == "tool.after"]
    assert len(before) == 1
    assert len(after) == 1


@pytest.mark.asyncio
async def test_output_logging_wrap_tool_call():
    """OutputLoggingMiddleware 记录 tool_input + tool_output 日志。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    mw = OutputLoggingMiddleware(identity=identity)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "result text"

    result = await mw.awrap_tool_call(request, handler)
    assert result == "result text"
