"""思维轨迹面板 Widget。

展示 agent 的 thinking trace，包括：
- 当前阶段（理解查询→检索→分析→综合→回答）
- 每个阶段的状态（pending/active/done）
- 阶段详情（工具调用、推理片段等）

消费 family-agent thinking envelope 事件：
- thinking.phase_started: 新阶段开始
- thinking.entry_added: 阶段内添加条目
- thinking.completed: 思考完成
"""

from __future__ import annotations

from typing import Any

from rich.text import Text
from rich.tree import Tree
from textual.widgets import RichLog


class ThinkingPanel(RichLog):
    """思维轨迹面板。

    消费 family-agent thinking envelope 事件，
    增量更新阶段状态和详情。

    thinking envelope 事件格式::
        - phase_started: {type: "thinking", event_name: "thinking.phase_started",
                          payload: {phase_id, status, default_title?}}
        - entry_added:   {type: "thinking", event_name: "thinking.entry_added",
                          payload: {phase_id, entry: {entry_id, kind, text}}}
        - completed:     {type: "thinking", event_name: "thinking.completed",
                          payload: {status, result_kind?}}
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

    def update_trace(self, event: dict[str, Any]) -> None:
        """更新思维轨迹（接收 family-agent thinking envelope 事件）。

        事件格式：
        - phase_started: {type: "thinking", event_name: "thinking.phase_started",
                          payload: {phase_id, status, default_title?}}
        - entry_added:   {type: "thinking", event_name: "thinking.entry_added",
                          payload: {phase_id, entry: {entry_id, kind, text}}}
        - completed:     {type: "thinking", event_name: "thinking.completed",
                          payload: {status, result_kind?}}
        """
        event_name = event.get("event_name", "")
        payload = event.get("payload", {})

        if event_name == "thinking.phase_started":
            self._handle_phase_started(payload)
        elif event_name == "thinking.entry_added":
            self._handle_entry_added(payload)
        elif event_name == "thinking.completed":
            self._handle_completed(payload)

        self._render_trace()

    def _handle_phase_started(self, payload: dict[str, Any]) -> None:
        """处理 phase_started 事件。"""
        phase_id = payload.get("phase_id", "")
        title = payload.get("default_title", phase_id)
        status = payload.get("status", "active")

        self._current_trace["current_phase_id"] = phase_id
        self._current_trace["status"] = "active"

        # 添加或更新 step
        steps = self._current_trace.setdefault("steps", [])
        existing = None
        for s in steps:
            if s.get("id") == phase_id:
                existing = s
                break
        if existing is None:
            steps.append({"id": phase_id, "title": title, "status": status, "details": []})
        else:
            existing["status"] = status
            if title and not existing.get("title"):
                existing["title"] = title

    def _handle_entry_added(self, payload: dict[str, Any]) -> None:
        """处理 entry_added 事件。"""
        phase_id = payload.get("phase_id", "")
        entry = payload.get("entry", {})

        steps = self._current_trace.setdefault("steps", [])
        # 找到对应 phase 的 step
        step = None
        for s in steps:
            if s.get("id") == phase_id:
                step = s
                break
        if step is None:
            step = {"id": phase_id, "title": phase_id, "status": "active", "details": []}
            steps.append(step)

        # 追加 detail（去重 by entry_id）
        details = step.setdefault("details", [])
        entry_id = entry.get("entry_id", "")
        if entry_id and not any(d.get("entry_id") == entry_id for d in details):
            details.append(entry)

    def _handle_completed(self, payload: dict[str, Any]) -> None:
        """处理 completed 事件。"""
        self._current_trace["status"] = "done"
        self._current_trace.setdefault("final_result", {})
        self._current_trace["final_result"]["result_kind"] = payload.get("result_kind", "general_answer")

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
            kind = final_result.get("result_kind", "general_answer") if isinstance(final_result, dict) else str(final_result)
            self.write(Text(f"📋 结果类型: {kind}", style="bold green"))

    def clear_trace(self) -> None:
        """清空思维轨迹。"""
        self._current_trace = {}
        self.clear()
        self.write(Text("等待思维轨迹...", style="dim"))
