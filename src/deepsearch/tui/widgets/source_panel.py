"""检索来源面板 Widget。

展示 RAG 检索结果，包括：
- 来源文档路径/名称
- 相似度分数
- 内容片段预览
- collection 归属
"""

from __future__ import annotations

from typing import Any

from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.widgets import RichLog


class SourcePanel(RichLog):
    """检索来源面板。

    消费 SSE custom 事件中的 retrieval_result 类型，
    展示检索到的文档来源和分数。

    retrieval_result 事件格式（约定）::
        {
            "type": "custom",
            "name": "retrieval_result",
            "data": {
                "query": "如何优化数据库性能",
                "results": [
                    {
                        "source": "docs/performance.md",
                        "score": 0.89,
                        "content": "...",
                        "collection": "tech_docs"
                    },
                    ...
                ],
                "total": 5
            }
        }
    """

    def __init__(self):
        super().__init__(
            id="source-log",
            markup=True,
            max_lines=5000,
            wrap=True,
            auto_scroll=True,
        )
        # 当前检索结果
        self._results: list[dict[str, Any]] = []
        # 当前查询
        self._current_query: str = ""

    def render_results(
        self,
        query: str,
        results: list[dict[str, Any]],
    ) -> None:
        """渲染检索结果。

        参数:
            query: 检索查询文本
            results: 检索结果列表，每项含 source/score/content/collection
        """
        self._current_query = query
        self._results = results
        self._render()

    def add_result(self, result: dict[str, Any]) -> None:
        """增量添加一个检索结果。"""
        self._results.append(result)
        self._render()

    def _render(self) -> None:
        """渲染当前检索结果。"""
        self.clear()

        if not self._results:
            self.write(Text("暂无检索结果", style="dim"))
            return

        # 查询信息
        self.write(Text(f"🔍 查询: {self._current_query}", style="bold cyan"))
        self.write(Text(f"   找到 {len(self._results)} 条结果", style="dim"))
        self.write("")

        # 结果表格
        table = Table(show_header=True, header_style="bold", expand=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("分数", style="yellow", width=6)
        table.add_column("来源", style="cyan")
        table.add_column("集合", style="dim", width=12)

        for i, result in enumerate(self._results):
            score = result.get("score", 0.0)
            source = result.get("source", "未知")
            collection = result.get("collection", "-")

            # 分数着色
            if score >= 0.8:
                score_style = "green"
            elif score >= 0.5:
                score_style = "yellow"
            else:
                score_style = "red"

            table.add_row(
                str(i + 1),
                Text(f"{score:.3f}", style=score_style),
                source,
                collection,
            )

        self.write(table)

        # 内容预览
        self.write("")
        self.write(Text("📄 内容预览:", style="bold"))

        for i, result in enumerate(self._results):
            source = result.get("source", "未知")
            content = result.get("content", "")

            # 截断预览
            preview = content[:300]
            if len(content) > 300:
                preview += "..."

            panel = Panel(
                Text(preview),
                title=f"[{i + 1}] {source}",
                border_style="dim blue",
            )
            self.write(panel)

    def clear_results(self) -> None:
        """清空检索结果。"""
        self._results = []
        self._current_query = ""
        self.clear()
        self.write(Text("暂无检索结果", style="dim"))
