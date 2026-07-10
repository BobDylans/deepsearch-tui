"""App 斜杠命令集成测试。"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from deepsearch.tui.app import DeepSearchApp
from deepsearch.tui.widgets.input_area import ChatInput


@pytest.mark.asyncio
async def test_slash_command_intercepted():
    """斜杠命令不走 _send_message。"""
    app = DeepSearchApp()
    app._send_message = MagicMock()
    # query_one(ChatInput) 用于命令处理后清空输入框，但测试中 app 未挂载
    app.query_one = MagicMock(return_value=MagicMock(text="", cursor_location=(0, 0)))

    with patch("deepsearch.tui.app.handle_command", new_callable=AsyncMock) as mock_handle:
        mock_handle.return_value = True

        event = ChatInput.Submitted("/help")
        await app.on_chat_input_submitted(event)

        mock_handle.assert_called_once()
        app._send_message.assert_not_called()


@pytest.mark.asyncio
async def test_normal_message_not_intercepted():
    """普通消息不走命令处理。"""
    app = DeepSearchApp()
    app._send_message = MagicMock()

    with patch("deepsearch.tui.app.handle_command", new_callable=AsyncMock) as mock_handle:
        mock_handle.return_value = False

        event = ChatInput.Submitted("你好")
        await app.on_chat_input_submitted(event)

        app._send_message.assert_called_once_with("你好")
