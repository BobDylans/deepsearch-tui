"""DeepSearchClient.restore_session 测试。"""

import pytest
from deepsearch.tui.client import DeepSearchClient


@pytest.mark.asyncio
async def test_restore_session_with_messages():
    """有历史消息时返回结构化列表。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    # Mock get_state 返回值
    async def mock_get_state():
        return {
            "values": {
                "messages": [
                    {"type": "human", "content": "你好"},
                    {"type": "ai", "content": "你好！有什么可以帮你的？"},
                    {"type": "human", "content": "搜索TUI架构"},
                    {"type": "ai", "content": "TUI架构是...", "tool_calls": [{"name": "vector_search", "id": "tc1"}]},
                ]
            }
        }

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert len(messages) == 4
    assert messages[0] == {"role": "user", "content": "你好", "tool_calls": []}
    assert messages[1] == {"role": "ai", "content": "你好！有什么可以帮你的？", "tool_calls": []}
    assert messages[2] == {"role": "user", "content": "搜索TUI架构", "tool_calls": []}
    assert messages[3]["role"] == "ai"
    assert messages[3]["tool_calls"] == [{"name": "vector_search", "id": "tc1"}]


@pytest.mark.asyncio
async def test_restore_session_empty():
    """无消息时返回空列表。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    async def mock_get_state():
        return {"values": {}}

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert messages == []


@pytest.mark.asyncio
async def test_restore_session_failure():
    """get_state 失败时返回空列表（fail-open）。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    async def mock_get_state():
        raise Exception("connection error")

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert messages == []