"""MemorySettings 配置测试。"""

from deepsearch.config import AppSettings, load_settings
from deepsearch.utils.state import DeepSearchState


def test_memory_settings_defaults():
    """MemorySettings 有正确的默认值。"""
    settings = AppSettings()
    assert settings.memory.window_size == 10
    assert settings.memory.summary_threshold == 12
    assert settings.memory.summary_max_tokens == 500


def test_state_has_conversation_summary():
    """DeepSearchState 有 conversation_summary 字段。"""
    # TypedDict 用 annotations 声明字段，不支持无参构造
    # 验证字段存在于 annotations
    from typing import get_type_hints
    hints = get_type_hints(DeepSearchState, include_extras=True)
    assert "conversation_summary" in hints