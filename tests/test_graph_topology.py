"""graph 拓扑测试：验证 context_loader 在 main 之前。"""

from deepsearch.graphs.main.graph import build_deepsearch_graph


def test_graph_has_context_loader_node():
    """graph 包含 context_loader 节点。"""
    graph = build_deepsearch_graph()
    g = graph.get_graph()
    # nodes is a dict-like, .keys() gives node names
    nodes = list(g.nodes.keys())
    assert "context_loader" in nodes
    assert "main" in nodes
    assert "__start__" in nodes
    assert "__end__" in nodes


def _edges_from(g, source: str):
    """获取从 source 出发的所有边。LangGraph Graph.edges 是 Edge 列表。"""
    return [e for e in g.edges if e.source == source]


def test_graph_topology_order():
    """拓扑顺序：START → context_loader → main → END。"""
    graph = build_deepsearch_graph()
    g = graph.get_graph()

    # START → context_loader
    start_edges = _edges_from(g, "__start__")
    targets_from_start = [e.target for e in start_edges]
    assert "context_loader" in targets_from_start

    # context_loader → main
    cl_edges = _edges_from(g, "context_loader")
    targets_from_cl = [e.target for e in cl_edges]
    assert "main" in targets_from_cl

    # main → END
    main_edges = _edges_from(g, "main")
    targets_from_main = [e.target for e in main_edges]
    assert "__end__" in targets_from_main