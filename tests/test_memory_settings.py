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
    state = DeepSearchState()
    assert hasattr(state, "conversation_summary")
    assert state.conversation_summary == ""