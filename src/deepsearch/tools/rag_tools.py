from __future__ import annotations

"""RAG 工具：向量检索专用工具。

和 search_tools.py 的区别：
- search_tools.py 包含 vector_search / fulltext_search / read_document / list_collections
- rag_tools.py 提供更细粒度的 RAG 操作（如 metadata filtering、多 collection 路由）

当前 Phase 2 暂时只导出 search_tools 的工具，
后续 Phase 6 可能在这里加更复杂的 RAG 工具。
"""

from deepsearch.tools.search_tools import get_search_tools

__all__ = ["get_search_tools"]
