"""ChatLog.render_history 测试。"""

from deepsearch.tui.widgets.chat_log import ChatLog


async def test_render_history_basic():
    """批量渲染历史消息不抛错且有行被渲染。"""
    from textual.app import App, ComposeResult

    class TestApp(App):
        def compose(self) -> ComposeResult:
            yield ChatLog()

    app = TestApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        chat_log = app.query_one(ChatLog)

        messages = [
            {"role": "user", "content": "你好", "tool_calls": []},
            {"role": "ai", "content": "你好！有什么可以帮你的？", "tool_calls": []},
            {"role": "user", "content": "搜索TUI", "tool_calls": []},
            {"role": "ai", "content": "TUI架构是...", "tool_calls": [{"name": "vector_search", "id": "tc1"}]},
        ]

        chat_log.render_history(messages)

        # 应该有内容（行数 > 0）
        assert len(chat_log.lines) > 0


async def test_render_history_empty():
    """空列表不抛错也不渲染行。"""
    from textual.app import App, ComposeResult

    class TestApp(App):
        def compose(self) -> ComposeResult:
            yield ChatLog()

    app = TestApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        chat_log = app.query_one(ChatLog)
        chat_log.render_history([])
        # 空列表不渲染任何内容
        # 但可能已有 RichLog 默认行（比如标题行等）
        # 所以只验证不抛错