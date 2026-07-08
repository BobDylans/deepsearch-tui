"""ConversationSummarizer 测试。"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from deepsearch.services.memory.summarizer import ConversationSummarizer
from deepsearch.config import AppSettings


def _make_messages(n: int) -> list:
    """生成 n 条交替的 user/ai 消息。"""
    msgs = []
    for i in range(n):
        if i % 2 == 0:
            msgs.append(HumanMessage(content=f"用户消息{i}"))
        else:
            msgs.append(AIMessage(content=f"AI回复{i}"))
    return msgs


def _run(coro):
    """asyncio.run helper。"""
    return asyncio.run(coro)


def test_short_conversation_no_summary():
    """短对话（< threshold）全量保留，不调 LLM。"""
    settings = AppSettings()
    # 确保 threshold > 消息数
    settings.memory.summary_threshold = 12
    settings.memory.window_size = 10

    summarizer = ConversationSummarizer(settings)
    # Mock model — 不应该被调用
    summarizer._model = MagicMock()
    summarizer._model.ainvoke = AsyncMock()

    messages = _make_messages(4)  # 4条 < 12
    memory_text, new_summary = _run(summarizer.build_memory_text(messages, ""))

    assert new_summary == ""  # 不生成摘要
    assert "用户消息0" in memory_text
    assert "AI回复1" in memory_text
    assert "用户消息2" in memory_text
    assert "AI回复3" in memory_text
    summarizer._model.ainvoke.assert_not_called()  # LLM 未被调用


def test_long_conversation_triggers_summary():
    """长对话（> threshold）触发摘要。"""
    settings = AppSettings()
    settings.memory.summary_threshold = 6
    settings.memory.window_size = 4

    summarizer = ConversationSummarizer(settings)
    # Mock model 返回摘要文本
    mock_response = MagicMock()
    mock_response.content = "这是历史对话的摘要"
    summarizer._model = MagicMock()
    summarizer._model.ainvoke = AsyncMock(return_value=mock_response)

    messages = _make_messages(10)  # 10条 > 6
    memory_text, new_summary = _run(summarizer.build_memory_text(messages, ""))

    assert new_summary == "这是历史对话的摘要"
    assert "这是历史对话的摘要" in memory_text  # 摘要出现在记忆文本中
    # 近期消息也在
    assert "用户消息8" in memory_text or "AI回复9" in memory_text
    summarizer._model.ainvoke.assert_called_once()


def test_summary_cache_reused():
    """摘要缓存：窗口未滑动时复用缓存，不重新调 LLM。"""
    settings = AppSettings()
    settings.memory.summary_threshold = 6
    settings.memory.window_size = 4

    summarizer = ConversationSummarizer(settings)
    mock_response = MagicMock()
    mock_response.content = "缓存的摘要"
    summarizer._model = MagicMock()
    summarizer._model.ainvoke = AsyncMock(return_value=mock_response)

    # 第一轮：10条消息，触发摘要
    messages1 = _make_messages(10)
    _, summary1 = _run(summarizer.build_memory_text(messages1, ""))
    assert summary1 == "缓存的摘要"
    assert summarizer._model.ainvoke.call_count == 1

    # 第二轮：同样的10条消息 + cached_summary 非空 → 复用缓存
    messages2 = _make_messages(10)
    _, summary2 = _run(summarizer.build_memory_text(messages2, "缓存的摘要"))
    # 旧消息集未变，应复用缓存
    assert summary2 == "缓存的摘要"
    assert summarizer._model.ainvoke.call_count == 1  # 仍只调用1次


def test_format_message():
    """单条消息格式化正确。"""
    settings = AppSettings()
    summarizer = ConversationSummarizer(settings)

    assert summarizer._format_message(HumanMessage(content="你好")) == "用户: 你好"
    assert summarizer._format_message(AIMessage(content="你好！")) == "AI: 你好！"
