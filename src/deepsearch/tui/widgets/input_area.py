"""多行输入框 Widget。

基于 TextArea 的多行输入组件，支持：
- 多行编辑（Enter 换行）
- Ctrl+Enter 发送
- 发送后自动清空和重新聚焦
"""

from __future__ import annotations

from textual import events
from textual.message import Message
from textual.widgets import TextArea


class ChatInput(TextArea):
    """对话输入框。

    使用 TextArea 而非 Input，因为需要多行编辑能力。
    快捷键：
    - Ctrl+Enter: 发送消息
    - Enter: 换行（TextArea 默认行为）
    """

    def __init__(self):
        super().__init__(
            id="input-area",
            soft_wrap=True,
            show_line_numbers=False,
        )
        # 占位提示文本
        self._placeholder = "输入你的问题... (Ctrl+Enter 发送)"

    def on_mount(self) -> None:
        """挂载时设置焦点和样式。"""
        self.focus()

    def on_key(self, event: events.Key) -> None:
        """处理快捷键。"""
        # Ctrl+Enter 发送消息
        if event.key == "ctrl+enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                # 发送 Submitted 消息给 App
                self.post_message(self.Submitted(text))
                # 清空输入框
                self.text = ""
                self.cursor_location = (0, 0)

    class Submitted(Message):
        """发送消息事件。"""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text
