"""retrieval_result custom 事件发送测试。"""

from unittest.mock import patch
from deepsearch.tools.search_tools import _emit_retrieval_result


def test_emit_retrieval_result_with_writer():
    """有 stream writer 时发送 retrieval_result 事件。"""
    captured = []

    def mock_writer(event):
        captured.append(event)

    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=mock_writer):
        _emit_retrieval_result(
            query="如何优化性能",
            tool_name="vector_search",
            results=[
                {"source": "doc.md", "score": 0.89, "content": "内容...", "collection": "test"},
            ],
        )

    assert len(captured) == 1
    event = captured[0]
    assert event["type"] == "custom"
    assert event["name"] == "retrieval_result"
    assert event["data"]["query"] == "如何优化性能"
    assert event["data"]["tool"] == "vector_search"
    assert len(event["data"]["results"]) == 1
    assert event["data"]["results"][0]["source"] == "doc.md"
    assert event["data"]["total"] == 1


def test_emit_retrieval_result_no_writer():
    """无 stream writer 时不抛错。"""
    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=None):
        # 不应抛异常
        _emit_retrieval_result("test", "vector_search", [])


def test_emit_retrieval_result_empty_results():
    """空结果列表也正常发送。"""
    captured = []
    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=lambda e: captured.append(e)):
        _emit_retrieval_result("无匹配查询", "fulltext_search", [])

    assert len(captured) == 1
    assert captured[0]["data"]["total"] == 0
