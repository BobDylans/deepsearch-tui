"""context_loader 节点测试。"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage

from deepsearch.graphs.main.nodes.context_loader import context_loader_node


@pytest.mark.asyncio
async def test_context_loader_short_conversation():
    """短对话：全量保留，无摘要。"""
    state = {
        "messages": [
            HumanMessage(content="你好"),
            AIMessage(content="你好！"),
        ],
        "conversation_summary": "",
    }

    with patch("deepsearch.graphs.main.nodes.context_loader.get_summarizer") as mock_get, \
         patch("deepsearch.services.rag.retriever.RetrievalService") as mock_rs:
        mock_summarizer = MagicMock()
        mock_summarizer.build_memory_text = AsyncMock(return_value=("用户: 你好\nAI: 你好！", ""))
        mock_get.return_value = mock_summarizer

        mock_service = MagicMock()
        mock_service.list_collections = MagicMock(return_value=[{"name": "test", "document_count": 5}])
        mock_rs.return_value = mock_service

        result = await context_loader_node(state)

    assert "conversation_memory_text" in result
    assert result["conversation_memory_text"] == "用户: 你好\nAI: 你好！"
    assert result["conversation_summary"] == ""
    assert "collections_metadata" in result
    assert len(result["collections_metadata"]) == 1


@pytest.mark.asyncio
async def test_context_loader_empty_messages():
    """空消息列表：返回空记忆文本。"""
    state = {"messages": [], "conversation_summary": ""}

    with patch("deepsearch.graphs.main.nodes.context_loader.get_summarizer") as mock_get, \
         patch("deepsearch.services.rag.retriever.RetrievalService") as mock_rs:
        mock_summarizer = MagicMock()
        mock_summarizer.build_memory_text = AsyncMock(return_value=("", ""))
        mock_get.return_value = mock_summarizer

        mock_service = MagicMock()
        mock_service.list_collections = MagicMock(return_value=[])
        mock_rs.return_value = mock_service

        result = await context_loader_node(state)

    assert result["conversation_memory_text"] == ""
    assert result["conversation_summary"] == ""
    assert result["collections_metadata"] == []


@pytest.mark.asyncio
async def test_context_loader_uses_cached_summary():
    """使用缓存的摘要。"""
    state = {
        "messages": [HumanMessage(content=f"msg{i}") for i in range(20)],
        "conversation_summary": "缓存的摘要文本",
    }

    with patch("deepsearch.graphs.main.nodes.context_loader.get_summarizer") as mock_get, \
         patch("deepsearch.services.rag.retriever.RetrievalService") as mock_rs:
        mock_summarizer = MagicMock()
        mock_summarizer.build_memory_text = AsyncMock(return_value=("历史摘要+近期对话", "缓存的摘要文本"))
        mock_get.return_value = mock_summarizer

        mock_service = MagicMock()
        mock_service.list_collections = MagicMock(return_value=[])
        mock_rs.return_value = mock_service

        result = await context_loader_node(state)

    # 传递了 cached_summary
    mock_summarizer.build_memory_text.assert_called_once()
    call_args = mock_summarizer.build_memory_text.call_args
    # cached_summary 应该被传入了
    assert "缓存的摘要文本" in str(call_args)