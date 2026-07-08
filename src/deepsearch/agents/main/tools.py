from __future__ import annotations

"""工具装配：把检索工具链组装给 agent。
"""

from deepsearch.tools import get_search_tools


def build_conversation_tools() -> list:
    """组装对话 agent 的工具集。

    Phase 2: 只有检索工具链
    后续 Phase 3 可能加 UI 工具（emit_card / ask_user_choice）
    """
    return get_search_tools()
