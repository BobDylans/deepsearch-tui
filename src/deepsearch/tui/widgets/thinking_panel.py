"""思维轨迹面板 Widget。

展示 agent 的 thinking trace，包括：
- 当前阶段（理解查询→检索→分析→综合→回答）
- 每个阶段的状态（pending/active/done）
- 阶段详情（工具调用、推理片段等）
"""

from __future__ import annotations

from typing import Any

from rich.text import Text
from rich.tree import Tree
from textual.widgets import RichLog


class ThinkingPanel(RichLog):
    """思维轨迹面板。

    消费 SSE custom 事件中的 thinking_trace 类型，
    增量更新阶段状态和详情。

    thinking_trace 事件格式（参考 family-agent）::
        {
            "type": "ui",
            "id": "thinking:{run_id}",
            "name": "thinking_trace",
            "props": {
                "status": "active",
                "current_phase_id": "retrieving",
                "steps": [
                    {
                        "id": "understanding_query",
                        "title": "正在理解你的查询意图",
                        "status": "done",
                        "details": [...]
                    },
                    ...
                ]
            },
            "metadata": {"merge": true}
        }
    """

    # 阶段图标
    STATUS_ICONS = {
        "pending": "○",
        "active": "⏳",
        "done": "✓",
    }

    # 阶段颜色
    STATUS_STYLES = {
        "pending": "dim",
        "active": "bold blue",
        "done": "green",
    }

    def __init__(self):
        super().__init__(
            id="thinking-log",
            markup=True,
            max_lines=5000,
            wrap=True,
            auto_scroll=True,
        )
        # 当前 thinking trace 的完整状态（用于增量合并）
        self._current_trace: dict[str, Any] = {}

    def update_trace(self, trace_data: dict[str, Any]) -> None:
        """更新思维轨迹。

        支持增量合并（metadata.merge=true 时）。
        每次 update 都重新渲染整个面板。
        """
        props = trace_data.get("props", {})

        # 增量合并
        if trace_data.get("metadata", {}).get("merge", False):
            self._merge_trace(props)
        else:
            self._current_trace = props.copy()

        self._render_trace()

    def _merge_trace(self, new_props: dict[str, Any]) -> None:
        """增量合并 thinking trace props。"""
        current = self._current_trace

        # 合并标量字段
        for key in ("status", "current_phase_id", "final_result"):
            if key in new_props:
                current[key] = new_props[key]

        # 合并 steps（按 id 去重合并）
        if "steps" in new_props:
            existing_steps = {s.get("id"): s for s in current.get("steps", [])}
            for new_step in new_props["steps"]:
                step_id = new_step.get("id")
                if step_id in existing_steps:
                    # 合并已有 step
                    existing = existing_steps[step_id]
                    for key, val in new_step.items():
                        if key == "details":
                            # details 列表追加
                            existing.setdefault("details", [])
                            existing["details"].extend(val)
                        else:
                            existing[key] = val
                else:
                    # 新 step
                    current.setdefault("steps", []).append(new_step)

    def _render_trace(self) -> None:
        """渲染当前 thinking trace。"""
        self.clear()

        trace = self._current_trace
        overall_status = trace.get("status", "pending")
        current_phase = trace.get("current_phase_id", "")
        steps = trace.get("steps", [])

        if not steps:
            self.write(Text("等待思维轨迹...", style="dim"))
            return

        # 整体状态
        status_text = {
            "active": "🧠 思考中...",
            "done": "✅ 思考完成",
            "pending": "⏸️ 等待开始",
        }.get(overall_status, "⏸️ 等待")
        self.write(Text(status_text, style="bold"))
        self.write("")

        # 渲染步骤树
        tree = Tree("💭 推理过程", style="dim")

        for step in steps:
            step_id = step.get("id", "")
            title = step.get("title", step_id)
            step_status = step.get("status", "pending")
            details = step.get("details", [])

            icon = self.STATUS_ICONS.get(step_status, "○")
            style = self.STATUS_STYLES.get(step_status, "dim")

            # 当前活跃步骤加粗
            is_current = step_id == current_phase and step_status == "active"
            if is_current:
                style = "bold yellow"

            branch = tree.add(Text(f"{icon} {title}", style=style))

            # 渲染详情
            for detail in details:
                kind = detail.get("kind", "fact")
                text = detail.get("text", "")
                agent_name = detail.get("agent_name", "")

                detail_icon = {"fact": "📝", "action": "⚡"}.get(kind, "•")
                detail_text = f"{detail_icon} {text}"
                if agent_name:
                    detail_text += f" [{agent_name}]"

                branch.add(Text(detail_text, style="dim"))

        self.write(tree)

        # 最终结果
        final_result = trace.get("final_result")
        if final_result:
            self.write("")
            self.write(Text("📋 最终结果:", style="bold green"))
            self.write(final_result)

    def clear_trace(self) -> None:
        """清空思维轨迹。"""
        self._current_trace = {}
        self.clear()
        self.write(Text("等待思维轨迹...", style="dim"))
