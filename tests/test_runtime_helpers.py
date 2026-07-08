"""runtime helpers 测试：stream writer ContextVar + run_id 解析。"""

from deepsearch.runtime.stream_writer import (
    get_root_stream_writer,
    reset_root_stream_writer,
    set_root_stream_writer,
)
from deepsearch.utils.runtime_ids import resolve_run_id


def test_stream_writer_set_get_reset():
    """set -> get -> reset 流程正确。"""
    assert get_root_stream_writer() is None

    token = set_root_stream_writer(lambda x: None)
    assert get_root_stream_writer() is not None

    reset_root_stream_writer(token)
    assert get_root_stream_writer() is None


def test_resolve_run_id_from_config():
    """从 config.configurable.run_id 解析 run_id。"""
    config = {"configurable": {"run_id": "r-123"}}
    assert resolve_run_id(config=config) == "r-123"


def test_resolve_run_id_default():
    """无 config 时返回默认值。"""
    assert resolve_run_id(config=None, default="fallback") == "fallback"


def test_resolve_run_id_from_top_level():
    """从 config 顶层 run_id 解析。"""
    config = {"run_id": "r-top", "configurable": {}}
    assert resolve_run_id(config=config) == "r-top"