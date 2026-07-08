from __future__ import annotations

"""Agent spec：agent 静态配置。

Phase 2 精简版：只有一个 main agent，没有 need/supply specialist。
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MainAgentSpec:
    """主对话 agent 静态配置。"""

    agent_name: str = "deepsearch_main"
    domain: str = "search"
    graph_scope: str = "main"
    # 工具名 → thinking 阶段标题（ThinkingMiddleware 用）
    phase_titles_by_tool_name: dict[str, str] = field(default_factory=lambda: {
        "vector_search": "正在检索文档",
        "fulltext_search": "正在检索文档",
        "read_document": "正在分析文档",
        "list_collections": "正在查看知识库",
    })


MAIN_AGENT_SPEC = MainAgentSpec()
