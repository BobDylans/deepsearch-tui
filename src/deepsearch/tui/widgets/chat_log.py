"""对话区 Widget。

基于 RichLog 的对话历史显示组件，支持：
- 用户/AI/工具消息区分渲染
- AI 回复 token 级流式追加
- 工具调用摘要折叠显示
- Markdown 渲染
"""

from __future__ import annotations

from typing import Any

from rich.markdown import Markdown
from rich.text import Text
from textual.widgets import RichLog


class ChatLog(RichLog):
    """对话区，展示用户消息和 AI 流式回复。

    设计要点：
    - 使用 RichLog 而非 Log，支持 Rich markup 和 Markdown 渲染
    - max_lines=10000 防止无限内存增长
    - auto_scroll=True 确保新内容自动滚动到底部
    - markup=True 支持 Rich 颜色标记
    """

    def __init__(self):
        super().__init__(
            id="conversation",
            markup=True,
            max_lines=10000,
            wrap=True,
            auto_scroll=True,
        )
        # 当前 AI 回复的累积文本（用于流式追加）
        self._current_ai_text: str = ""
        # 是否正在流式接收 AI 回复
        self._is_streaming_ai: bool = False

    def render_user_message(self, text: str) -> None:
        """渲染用户消息。"""
        # 先结束上一次的 AI 流式（如果有的话）
        self._finalize_ai_stream()

        # 用户消息用青色加粗
        self.write(Text(f"🧑 你:", style="bold cyan"))
        self.write(text)
        self.write("")  # 空行分隔

    def render_ai_chunk(self, chunk: str) -> None:
        """渲染 AI 回复的流式 chunk。

        token 级追加到当前 AI 消息。
        首次调用时先写入 "🤖 AI:" 前缀。
        """
        if not self._is_streaming_ai:
            # 开始新的 AI 回复
            self._is_streaming_ai = True
            self._current_ai_text = ""
            self.write(Text(f"🤖 AI:", style="bold green"))

        # 累积文本
        self._current_ai_text += chunk

        # 逐字写入（不换行）
        # RichLog.write 默认会换行，我们用 shrink=False 避免换行
        self.write(chunk, shrink=False, animate=False)

    def render_ai_complete(self, full_text: str) -> None:
        """AI 回复完成时渲染完整文本（含 Markdown 格式）。

        在流式结束后用 Markdown 重新渲染完整回复，
        确保表格、代码块等格式正确显示。
        """
        self._finalize_ai_stream()

        # 如果完整文本和已渲染的流式文本不同，才重新渲染
        # 通常情况下流式已经渲染了全文，这里只做格式化对齐
        # 如果流式没来得及渲染（如非流式模式），直接 Markdown 渲染
        if full_text and not self._is_streaming_ai:
            self.write(Text(f"🤖 AI:", style="bold green"))
            try:
                self.write(Markdown(full_text))
            except Exception:
                self.write(full_text)
            self.write("")

    def render_tool_call(self, tool_name: str, args: dict[str, Any] | str) -> None:
        """渲染工具调用摘要。"""
        self._finalize_ai_stream()

        # 工具调用用暗黄色，折叠显示
        args_str = str(args)
        if len(args_str) > 200:
            args_str = args_str[:200] + "..."

        self.write(
            Text(f"  🔧 {tool_name}({args_str})", style="dim yellow"),
            shrink=False,
        )

    def render_tool_result(self, tool_name: str, result: str) -> None:
        """渲染工具返回结果摘要。"""
        # 结果截断显示
        result_preview = result[:300]
        if len(result) > 300:
            result_preview += "..."

        self.write(
            Text(f"  ✅ {tool_name}: {result_preview}", style="dim green"),
            shrink=False,
        )

    def render_thinking_step(self, title: str, status: str = "active") -> None:
        """渲染思维步骤简报（详细内容在侧边面板）。"""
        self._finalize_ai_stream()

        status_icon = {"active": "⏳", "done": "✓", "pending": "○"}.get(status, "○")
        style = {"active": "dim blue", "done": "dim green", "pending": "dim"}.get(
            status, "dim"
        )

        self.write(Text(f"  {status_icon} {title}", style=style), shrink=False)

    def render_interrupt(
        self,
        title: str,
        hint: str = "",
        options: list[dict[str, str]] | None = None,
    ) -> None:
        """渲染阻塞式交互（interrupt）。

        显示标题、提示和选项列表，用户按数字键选择。
        """
        self._finalize_ai_stream()

        self.write(Text(f"\n┌─ {title} ─┐", style="bold yellow"))
        if hint:
            self.write(Text(f"│ {hint}", style="yellow"))

        if options:
            for i, opt in enumerate(options):
                label = opt.get("label", opt.get("value", str(i + 1)))
                self.write(Text(f"│ [{i + 1}] {label}", style="cyan"))

        self.write(Text("└─────────┘", style="yellow"))
        self.write("")

    def render_error(self, message: str) -> None:
        """渲染错误消息。"""
        self._finalize_ai_stream()
        self.write(Text(f"❌ 错误: {message}", style="bold red"))
        self.write("")

    def render_system(self, message: str) -> None:
        """渲染系统消息（如连接状态、会话切换等）。"""
        self._finalize_ai_stream()
        self.write(Text(f"ℹ️ {message}", style="dim blue"))
        self.write("")

    def _finalize_ai_stream(self) -> None:
        """结束当前 AI 流式回复。

        在流式结束后调用，添加空行分隔。
        如果有累积的文本，尝试用 Markdown 重新格式化。
        """
        if self._is_streaming_ai:
            self._is_streaming_ai = False
            # 用 Markdown 重新渲染完整回复（格式对齐）
            if self._current_ai_text:
                # 注意：RichLog 已经写入了流式文本，这里不重写
                # 只添加空行分隔
                pass
            self.write("")  # 空行分隔
            self._current_ai_text = ""

    def render_history(self, messages: list[dict[str, Any]]) -> None:
        """批量渲染历史消息（会话恢复时调用）。

        遍历消息列表，按类型渲染到 ChatLog。
        AI 消息中的 tool_calls 也会渲染为工具调用摘要。

        Args:
            messages: [{"role": "user"|"ai", "content": str, "tool_calls": list}, ...]
        """
        if not messages:
            return

        self.render_system(f"恢复历史会话（{len(messages)} 条消息）\n")

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls", []) or []

            if role == "user":
                self.render_user_message(content)
            elif role == "ai":
                # 先渲染 tool_calls（如果有）
                for tc in tool_calls:
                    tc_name = tc.get("name", "unknown") if isinstance(tc, dict) else str(tc)
                    self.render_tool_call(tc_name, {})
                # 再渲染 AI 文本回复
                if content:
                    self.render_ai_complete(content)
            # 忽略其他角色

    def clear_conversation(self) -> None:
        """清空对话区。"""
        self.clear()
        self._current_ai_text = ""
        self._is_streaming_ai = False
