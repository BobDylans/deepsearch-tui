from __future__ import annotations

"""工具显示名映射（中文）。

用于 thinking trace 中展示用户可读的工具名称。
"""

TOOL_DISPLAY_NAMES: dict[str, str] = {
    "vector_search": "向量检索",
    "fulltext_search": "全文检索",
    "read_document": "阅读文档",
    "list_collections": "知识库列表",
}


def get_tool_display_name(tool_name: str) -> str:
    """获取工具的中文显示名。未注册则返回英文原名。"""
    return TOOL_DISPLAY_NAMES.get(tool_name, tool_name)
