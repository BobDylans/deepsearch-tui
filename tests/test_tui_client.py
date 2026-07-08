"""TUI SSE client 单元测试。

验证 SSE 解析逻辑和 client 的基本行为。
使用 pytest-httpx mock HTTP 响应。
"""

import json

import httpx
import pytest

from deepsearch.tui.client import DeepSearchClient, SSEEvent


@pytest.mark.asyncio
async def test_parse_sse_stream():
    """测试 SSE 流解析。

    构造一个包含多帧的 SSE 流，验证解析结果正确。
    """
    # 构造 SSE 流
    sse_lines = [
        'event: metadata\r\n',
        'data: {"run_id": "test-run-123"}\r\n',
        '\r\n',
        'event: messages/partial\r\n',
        'data: {"type": "ai", "content": "你好"}\r\n',
        '\r\n',
        'event: custom\r\n',
        'data: {"type": "ui", "name": "thinking_trace", "props": {}}\r\n',
        '\r\n',
    ]

    # 构造 mock response
    async def aiter_lines():
        for line in sse_lines:
            yield line

    # 创建一个 mock response 对象
    class MockResponse:
        def aiter_lines(self):
            return aiter_lines()

    # 创建 client 并解析
    client = DeepSearchClient("http://localhost:8123")
    events = []
    async for event in client._parse_sse_stream(MockResponse()):
        events.append(event)

    # 验证解析结果
    assert len(events) == 3

    # 第一帧：metadata
    assert events[0].event_type == "metadata"
    assert events[0].data["run_id"] == "test-run-123"
    # run_id 应该被提取
    assert client.run_id == "test-run-123"

    # 第二帧：messages/partial
    assert events[1].event_type == "messages/partial"
    assert events[1].data["type"] == "ai"
    assert events[1].data["content"] == "你好"

    # 第三帧：custom
    assert events[2].event_type == "custom"
    assert events[2].data["name"] == "thinking_trace"


@pytest.mark.asyncio
async def test_parse_sse_subgraph_namespace():
    """测试带 subgraph 命名空间的 SSE 事件解析。"""
    sse_lines = [
        'event: custom|family-main:abc123\r\n',
        'data: {"type": "ui", "name": "thinking_trace"}\r\n',
        '\r\n',
    ]

    async def aiter_lines():
        for line in sse_lines:
            yield line

    class MockResponse:
        def aiter_lines(self):
            return aiter_lines()

    client = DeepSearchClient("http://localhost:8123")
    events = []
    async for event in client._parse_sse_stream(MockResponse()):
        events.append(event)

    assert len(events) == 1
    # 命名空间后缀应该保留在 event_type 中
    assert "custom" in events[0].event_type
    assert "family-main" in events[0].event_type


@pytest.mark.asyncio
async def test_health_check_failure():
    """测试 health check 在 server 不可达时返回 False。"""
    client = DeepSearchClient("http://127.0.0.1:99999")
    result = await client.health_check()
    assert result is False


@pytest.mark.asyncio
async def test_ensure_thread(httpx_mock):
    """测试 thread 创建。"""
    httpx_mock.add_response(
        method="POST",
        url="http://localhost:8123/threads",
        json={"thread_id": "test-thread-1"},
    )

    client = DeepSearchClient("http://localhost:8123")
    thread_id = await client.ensure_thread()
    assert thread_id == "test-thread-1"

    # 第二次调用应该复用已有的 thread_id
    thread_id_2 = await client.ensure_thread()
    assert thread_id_2 == "test-thread-1"

    await client.close()
