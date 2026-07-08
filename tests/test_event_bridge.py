"""EventBridge 单元测试。

验证 SSE 事件到 UI 渲染的分发逻辑。
"""

import pytest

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
async def test_dispatch_thinking_trace(bridge):
    """测试 thinking_trace custom 事件分发。"""
    event = SSEEvent(
        event_type="custom",
        data={
            "type": "ui",
            "name": "thinking_trace",
            "props": {
                "status": "active",
                "current_phase_id": "retrieving",
                "steps": [
                    {
                        "id": "understanding_query",
                        "title": "正在理解你的查询意图",
                        "status": "done",
                    },
                    {
                        "id": "retrieving",
                        "title": "正在检索相关知识",
                        "status": "active",
                    },
                ],
            },
            "metadata": {"merge": False},
        },
    )
    await bridge.dispatch(event)
    # thinking panel 应该有数据
    assert bridge.thinking_panel._current_trace.get("current_phase_id") == "retrieving"
    assert len(bridge.thinking_panel._current_trace.get("steps", [])) == 2


@pytest.mark.asyncio
async def test_dispatch_thinking_trace_merge(bridge):
    """测试 thinking_trace 增量合并。"""
    # 第一帧
    event1 = SSEEvent(
        event_type="custom",
        data={
            "type": "ui",
            "name": "thinking_trace",
            "props": {
                "status": "active",
                "current_phase_id": "understanding_query",
                "steps": [
                    {
                        "id": "understanding_query",
                        "title": "正在理解你的查询意图",
                        "status": "active",
                    },
                ],
            },
            "metadata": {"merge": False},
        },
    )
    await bridge.dispatch(event1)

    # 第二帧（增量合并）
    event2 = SSEEvent(
        event_type="custom",
        data={
            "type": "ui",
            "name": "thinking_trace",
            "props": {
                "current_phase_id": "retrieving",
                "steps": [
                    {
                        "id": "understanding_query",
                        "status": "done",
                    },
                    {
                        "id": "retrieving",
                        "title": "正在检索相关知识",
                        "status": "active",
                    },
                ],
            },
            "metadata": {"merge": True},
        },
    )
    await bridge.dispatch(event2)

    trace = bridge.thinking_panel._current_trace
    # 合并后应该有两个 step
    assert len(trace.get("steps", [])) == 2
    # understanding_query 状态应该更新为 done
    steps = {s["id"]: s for s in trace["steps"]}
    assert steps["understanding_query"]["status"] == "done"
    assert steps["retrieving"]["status"] == "active"
    # current_phase_id 应该更新
    assert trace["current_phase_id"] == "retrieving"


@pytest.mark.asyncio
async def test_dispatch_retrieval_result(bridge):
    """测试检索结果 custom 事件分发。"""
    event = SSEEvent(
        event_type="custom",
        data={
            "type": "custom",
            "name": "retrieval_result",
            "data": {
                "query": "如何优化性能",
                "results": [
                    {
                        "source": "docs/perf.md",
                        "score": 0.89,
                        "content": "优化方案...",
                        "collection": "tech_docs",
                    },
                ],
                "total": 1,
            },
        },
    )
    await bridge.dispatch(event)
    # source panel 应该有结果
    assert len(bridge.source_panel._results) == 1
    assert bridge.source_panel._current_query == "如何优化性能"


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


@pytest.mark.asyncio
async def test_dispatch_subgraph_namespace(bridge):
    """测试带 subgraph 命名空间的事件分发。"""
    event = SSEEvent(
        event_type="custom|family-main:abc123",
        data={
            "type": "ui",
            "name": "thinking_trace",
            "props": {"status": "active"},
            "metadata": {"merge": False},
        },
    )
    await bridge.dispatch(event)
    # 应该正确分发到 thinking panel
    assert bridge.thinking_panel._current_trace.get("status") == "active"
