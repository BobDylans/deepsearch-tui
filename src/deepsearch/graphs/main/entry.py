from __future__ import annotations

"""DeepSearch 主图模块级 graph 单例。

langgraph.json 引用此模块的 `graph` 属性。
"""

from deepsearch.graphs.main.graph import build_deepsearch_graph

_cached_graph = None


def get_graph():
    """懒加载并缓存 graph 实例。"""
    global _cached_graph
    if _cached_graph is None:
        _cached_graph = build_deepsearch_graph()
    return _cached_graph


# 模块级真实导出，langgraph.json 引用
graph = get_graph()
