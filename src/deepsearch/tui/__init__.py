"""DeepSearch TUI 前端包。

这个包实现了基于 Textual 的终端 TUI 前端，
通过 HTTP/SSE 与 LangGraph API server 交互。

核心模块：
- app.py: Textual App 主类，布局和快捷键
- client.py: LangGraph SSE client 封装
- event_bridge.py: SSE 事件 → UI 渲染分发
- widgets/: 自定义 Widget 组件
- theme.tcss: Textual CSS 主题
"""

from deepsearch.tui.app import DeepSearchApp

__all__ = ["DeepSearchApp"]
