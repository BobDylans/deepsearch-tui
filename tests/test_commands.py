"""斜杠命令解析测试。"""

import pytest
from unittest.mock import MagicMock, AsyncMock
from deepsearch.tui.commands import parse_command, COMMANDS, handle_command


def test_parse_command_index():
    """解析 /index 命令。"""
    cmd, args = parse_command("/index ./docs/api.md api_docs")
    assert cmd == "index"
    assert args == ["./docs/api.md", "api_docs"]


def test_parse_command_collections():
    """解析 /collections 命令（无参数）。"""
    cmd, args = parse_command("/collections")
    assert cmd == "collections"
    assert args == []


def test_parse_command_delete():
    """解析 /delete 命令。"""
    cmd, args = parse_command("/delete old_docs")
    assert cmd == "delete"
    assert args == ["old_docs"]


def test_parse_command_help():
    """解析 /help 命令。"""
    cmd, args = parse_command("/help")
    assert cmd == "help"
    assert args == []


def test_parse_command_not_a_command():
    """非斜杠开头的输入返回 None。"""
    assert parse_command("你好") is None
    assert parse_command("/ unknown") is None  # 未知命令
    assert parse_command("") is None


def test_commands_dict_has_all():
    """COMMANDS 字典包含所有命令。"""
    assert "index" in COMMANDS
    assert "collections" in COMMANDS
    assert "delete" in COMMANDS
    assert "help" in COMMANDS


@pytest.mark.asyncio
async def test_handle_command_help():
    """/help 渲染命令列表到 ChatLog。"""
    app = MagicMock()
    chat_log = MagicMock()
    app.query_one.return_value = chat_log

    result = await handle_command("/help", app)
    assert result is True
    # render_system 被调用
    chat_log.render_system.assert_called_once()
    rendered_text = chat_log.render_system.call_args[0][0]
    assert "index" in rendered_text
    assert "collections" in rendered_text


@pytest.mark.asyncio
async def test_handle_command_not_a_command():
    """非命令返回 False。"""
    app = MagicMock()
    result = await handle_command("你好", app)
    assert result is False


@pytest.mark.asyncio
async def test_handle_command_index_missing_args():
    """/index 参数不足时提示用法。"""
    app = MagicMock()
    chat_log = MagicMock()
    app.query_one.return_value = chat_log

    result = await handle_command("/index", app)
    assert result is True
    chat_log.render_system.assert_called_once()
    assert "用法" in chat_log.render_system.call_args[0][0]