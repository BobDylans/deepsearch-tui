"""EventBridge 单元测试。

验证 SSE 事件到 UI 渲染的分发逻辑。
"""

import pytest
from unittest.mock import MagicMock

from deepsearch.tui.client import SSEEvent
from deepsearch.tui.event_bridge import EventBridge
from deepsearch.tui.widgets.chat_log import ChatLog
from deepsearch.tui.widgets.source_panel import SourcePanel
from deepsearch.tui.widgets.thinking_panel import ThinkingPanel


@pytest.fixture
def bridge():
    """创建 EventBridge 实例（使用真实 Widget 但不挂载到 App）。"""
    chat_log = ChatLog()
    thinking_panel = ThinkingPanel()
    source_panel = SourcePanel()
    return EventBridge(
        chat_log=chat_log,
        thinking_panel=thinking_panel,
        source_panel=source_panel,
    )


def _make_bridge():
    """创建使用 MagicMock 的 EventBridge（隔离测试分发逻辑）。"""
    chat_log = MagicMock()
    thinking_panel = MagicMock()
    source_panel = MagicMock()
    return EventBridge(chat_log=chat_log, thinking_panel=thinking_panel, source_panel=source_panel)


# ---------------------------------------------------------------------------
# 协议无关测试（保留）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_metadata(bridge):
    """测试 metadata 事件分发。"""
    event = SSEEvent(
        event_type="metadata",
        data={"run_id": "test-run"},
    )
    await bridge.dispatch(event)
    # metadata 不应该改变 interrupt 状态
    assert bridge.is_interrupted is False


@pytest.mark.asyncio
async def test_dispatch_message_chunk(bridge):
    """测试 messages/partial 事件分发（AI 文本增量）。"""
    event = SSEEvent(
        event_type="messages/partial",
        data={"type": "ai", "content": "你好"},
    )
    await bridge.dispatch(event)
    # 不抛异常即通过


@pytest.mark.asyncio
async def test_dispatch_interrupt(bridge):
    """测试 interrupt 事件分发。"""
    event = SSEEvent(
        event_type="interrupt",
        data={
            "value": {
                "kind": "choice",
                "title": "请选择检索范围",
                "hint": "选择搜索哪些知识库",
                "options": [
                    {"label": "全部", "value": "all"},
                    {"label": "仅技术文档", "value": "tech"},
                ],
            }
        },
    )
    await bridge.dispatch(event)
    assert bridge.is_interrupted is True
    assert len(bridge.interrupt_options) == 2


@pytest.mark.asyncio
async def test_dispatch_error(bridge):
    """测试 error 事件分发。"""
    event = SSEEvent(
        event_type="error",
        data={"status_code": 500, "message": "Internal Server Error"},
    )
    await bridge.dispatch(event)
    # 不抛异常即通过


# ---------------------------------------------------------------------------
# 新协议测试（family-agent thinking envelope）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_thinking_phase_started():
    """thinking.phase_started 事件分发到 ThinkingPanel。"""
    bridge = _make_bridge()
    event = SSEEvent(
        event_type="custom",
        data={
            "type": "thinking",
            "event_name": "thinking.phase_started",
            "payload": {"phase_id": "understanding_query", "status": "active"},
        },
    )
    await bridge.dispatch(event)
    bridge.thinking_panel.update_trace.assert_called_once()


@pytest.mark.asyncio
async def test_dispatch_thinking_completed():
    """thinking.completed 事件分发到 ThinkingPanel。"""
    bridge = _make_bridge()
    event = SSEEvent(
        event_type="custom",
        data={
            "type": "thinking",
            "event_name": "thinking.completed",
            "payload": {"status": "completed"},
        },
    )
    await bridge.dispatch(event)
    bridge.thinking_panel.update_trace.assert_called_once()


@pytest.mark.asyncio
async def test_dispatch_retrieval_result():
    """retrieval_result 事件分发到 SourcePanel。"""
    bridge = _make_bridge()
    event = SSEEvent(
        event_type="custom",
        data={
            "type": "custom",
            "name": "retrieval_result",
            "data": {"query": "test", "results": [{"source": "a.md", "score": 0.9}]},
        },
    )
    await bridge.dispatch(event)
    bridge.source_panel.render_results.assert_called_once_with("test", [{"source": "a.md", "score": 0.9}])


@pytest.mark.asyncio
async def test_dispatch_thinking_envelope_integration(bridge):
    """thinking envelope 端到端测试（真实 Widget）。"""
    # 发送 phase_started
    event1 = SSEEvent(
        event_type="custom",
        data={
            "type": "thinking",
            "event_name": "thinking.phase_started",
            "payload": {"phase_id": "understanding_query", "status": "active", "default_title": "理解查询"},
        },
    )
    await bridge.dispatch(event1)

    trace = bridge.thinking_panel._current_trace
    assert trace.get("current_phase_id") == "understanding_query"
    assert trace.get("status") == "active"
    assert len(trace.get("steps", [])) == 1

    # 发送 entry_added
    event2 = SSEEvent(
        event_type="custom",
        data={
            "type": "thinking",
            "event_name": "thinking.entry_added",
            "payload": {
                "phase_id": "understanding_query",
                "entry": {"entry_id": "e1", "kind": "fact", "text": "用户在问性能优化"},
            },
        },
    )
    await bridge.dispatch(event2)

    steps = bridge.thinking_panel._current_trace.get("steps", [])
    assert len(steps) == 1
    assert len(steps[0].get("details", [])) == 1

    # 发送 completed
    event3 = SSEEvent(
        event_type="custom",
        data={
            "type": "thinking",
            "event_name": "thinking.completed",
            "payload": {"status": "completed", "result_kind": "general_answer"},
        },
    )
    await bridge.dispatch(event3)

    trace = bridge.thinking_panel._current_trace
    assert trace.get("status") == "done"


@pytest.mark.asyncio
async def test_dispatch_subgraph_namespace():
    """测试带 subgraph 命名空间的 thinking envelope 事件分发。"""
    bridge = _make_bridge()
    event = SSEEvent(
        event_type="custom|family-main:abc123",
        data={
            "type": "thinking",
            "event_name": "thinking.phase_started",
            "payload": {"phase_id": "retrieving", "status": "active"},
        },
    )
    await bridge.dispatch(event)
    bridge.thinking_panel.update_trace.assert_called_once()


# ---------------------------------------------------------------------------
# values 事件测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_values_aligns_messages():
    """values 事件中的 messages 被渲染到 ChatLog。"""
    bridge = _make_bridge()
    event = SSEEvent(
        event_type="values",
        data={
            "messages": [
                {"type": "human", "content": "你好"},
                {"type": "ai", "content": "你好！"},
            ]
        },
    )
    await bridge.dispatch(event)
    # render_history 被调用
    bridge.chat_log.render_history.assert_called_once()
    args = bridge.chat_log.render_history.call_args[0][0]
    assert len(args) == 2
    assert args[0]["role"] == "user"
    assert args[1]["role"] == "ai"
