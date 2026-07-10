"""DeepSearch TUI 主应用。

基于 Textual 的终端 TUI 前端，通过 HTTP/SSE 与 LangGraph API server 交互。

布局::

    ┌─────────────────────────────────────────────────┐
    │ Header: DeepSearch                               │
    ├──────────────────────────┬──────────────────────┤
    │                          │  侧边面板 (Tabbed)    │
    │  对话区 (RichLog)        │  ├ 思维轨迹 Tab       │
    │  - 用户消息              │  ├ 检索来源 Tab       │
    │  - AI 流式回复           │  └ 调试信息 Tab       │
    │  - 工具调用摘要          │                      │
    │                          │                      │
    ├──────────────────────────┴──────────────────────┤
    │ Input: [多行输入框]  Ctrl+Enter 发送              │
    ├─────────────────────────────────────────────────┤
    │ Footer: [发送] [中断] [新建] [主题] [侧栏]        │
    └─────────────────────────────────────────────────┘
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.theme import Theme
from textual.widgets import Footer, Header, RichLog, TabbedContent, TabPane, Static
from textual.worker import Worker

from deepsearch.tui.client import DeepSearchClient
from deepsearch.tui.event_bridge import EventBridge
from deepsearch.tui.session_store import SessionStore
from deepsearch.tui.widgets.chat_log import ChatLog
from deepsearch.tui.widgets.input_area import ChatInput
from deepsearch.tui.widgets.source_panel import SourcePanel
from deepsearch.tui.widgets.thinking_panel import ThinkingPanel
from deepsearch.tui.commands import handle_command

logger = logging.getLogger(__name__)


class DeepSearchApp(App):
    """DeepSearch TUI 主应用。

    通过 HTTP/SSE 与 LangGraph API server 交互，
    提供对话、检索结果展示、思维轨迹可视化。
    """

    CSS_PATH = "theme.tcss"
    TITLE = "DeepSearch"
    SUB_TITLE = "深度检索对话"

    BINDINGS = [
        Binding("ctrl+enter", "send_message", "发送"),
        Binding("ctrl+c", "cancel_stream", "中断"),
        Binding("ctrl+n", "new_session", "新建会话"),
        Binding("ctrl+t", "toggle_theme", "主题"),
        Binding("ctrl+h", "toggle_sidebar", "侧栏"),
    ]

    # 自定义 One Dark 主题（在 on_mount 中注册）
    _DARK_THEME = Theme(
        name="deepsearch-dark",
        primary="#61afef",      # One Dark 蓝
        secondary="#98c379",    # 绿
        accent="#e5c07b",       # 黄
        background="#282c34",   # One Dark 背景
        surface="#21242c",
        panel="#1e2128",
        dark=True,
    )
    _LIGHT_THEME = Theme(
        name="deepsearch-light",
        primary="#4271ae",
        secondary="#718c00",
        accent="#c82829",
        background="#fafafa",
        surface="#f0f0f0",
        panel="#e8e8e8",
        dark=False,
    )

    def __init__(self, base_url: str = "http://127.0.0.1:8123"):
        super().__init__()
        self.client = DeepSearchClient(base_url)
        self.event_bridge: EventBridge | None = None
        self.is_streaming: bool = False
        self.current_worker: Worker | None = None
        self._sidebar_visible: bool = True

        # 会话持久化
        self.session_store = SessionStore.load()

    def compose(self) -> ComposeResult:
        """构建 UI 布局。"""
        yield Header()

        with Horizontal(id="main-area"):
            # 对话区
            with Vertical(id="conversation-panel"):
                yield ChatLog()

            # 侧边面板
            with Vertical(id="side-panel"):
                with TabbedContent(id="side-tabs", classes="side-tabs"):
                    with TabPane("思维轨迹", id="tab-thinking"):
                        yield ThinkingPanel()
                    with TabPane("检索来源", id="tab-source"):
                        yield SourcePanel()
                    with TabPane("调试", id="tab-debug"):
                        yield RichLog(
                            id="debug-log",
                            markup=True,
                            max_lines=2000,
                            wrap=True,
                        )

        # 输入区
        yield ChatInput()

        # 状态栏
        with Horizontal(id="status-bar"):
            yield Static("就绪", id="status-text")

        yield Footer()

    async def on_mount(self) -> None:
        """挂载时初始化。"""
        # 注册自定义主题并激活
        self.register_theme(self._DARK_THEME)
        self.register_theme(self._LIGHT_THEME)
        self.theme = "deepsearch-dark"

        # 获取 widget 引用，创建 EventBridge
        chat_log = self.query_one(ChatLog)
        thinking_panel = self.query_one(ThinkingPanel)
        source_panel = self.query_one(SourcePanel)

        self.event_bridge = EventBridge(
            chat_log=chat_log,
            thinking_panel=thinking_panel,
            source_panel=source_panel,
        )

        # 检查 API server 连通性
        await self._check_server_health()

        # 恢复上次会话
        await self._restore_last_session()

        # 聚焦输入框
        self.query_one(ChatInput).focus()

    async def _check_server_health(self) -> None:
        """检查 API server 是否可达。"""
        status_text = self.query_one("#status-text", Static)

        healthy = await self.client.health_check()
        if healthy:
            status_text.update(f"✅ 已连接 {self.client.base_url}")
            self.query_one(ChatLog).render_system(
                f"已连接到 {self.client.base_url}\n"
                "输入问题开始对话，或输入 /help 查看命令。\n"
            )
        else:
            status_text.update(f"❌ 无法连接 {self.client.base_url}")
            self.query_one(ChatLog).render_error(
                f"无法连接到 API server ({self.client.base_url})\n"
                "请先启动 LangGraph server: uv run python -m deepsearch.cli.lang_dev dev --port 8123 --no-browser"
            )

    async def _restore_last_session(self) -> None:
        """恢复上次活跃会话的历史消息。"""
        active_thread_id = self.session_store.get_active()
        if not active_thread_id:
            return

        # 检查 server 是否可用
        healthy = await self.client.health_check()
        if not healthy:
            return

        # 拉取历史消息
        try:
            messages = await self.client.restore_session(active_thread_id)
        except Exception as e:
            logger.warning("restore_session_failed", error=str(e))
            return

        if not messages:
            return

        # 设置当前 thread_id
        self.client.thread_id = active_thread_id

        # 渲染历史消息
        chat_log = self.query_one(ChatLog)
        chat_log.render_history(messages)

        self.query_one("#status-text", Static).update(
            f"已恢复会话（{len(messages)} 条消息）"
        )

    # === 输入事件处理 ===

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        """处理输入框发送事件。"""
        text = event.text.strip()
        if not text or self.is_streaming:
            return

        # 斜杠命令拦截
        if text.startswith("/"):
            handled = await handle_command(text, self)
            if handled:
                # 清空输入框
                input_widget = self.query_one(ChatInput)
                input_widget.text = ""
                input_widget.cursor_location = (0, 0)
                return

        # 如果处于 interrupt 状态，走 resume 而非新消息
        if self.event_bridge and self.event_bridge.is_interrupted:
            self._handle_interrupt_response(text)
            return

        # 发送消息
        self._send_message(text)

    def _handle_interrupt_response(self, response: str) -> None:
        """处理 interrupt 的用户响应。"""
        # 尝试匹配选项编号
        if self.event_bridge and self.event_bridge.interrupt_options:
            options = self.event_bridge.interrupt_options
            try:
                idx = int(response) - 1
                if 0 <= idx < len(options):
                    value = options[idx].get("value", response)
                    self.event_bridge.reset_interrupt()
                    self._resume_run(value)
                    return
            except ValueError:
                pass

            # 直接用文本作为响应
            self.event_bridge.reset_interrupt()
            self._resume_run(response)
        else:
            self._resume_run(response)

    # === 动作（快捷键）===

    def action_send_message(self) -> None:
        """Ctrl+Enter 发送。"""
        input_widget = self.query_one(ChatInput)
        text = input_widget.text.strip()
        if text and not self.is_streaming:
            input_widget.text = ""
            input_widget.cursor_location = (0, 0)

            if self.event_bridge and self.event_bridge.is_interrupted:
                self._handle_interrupt_response(text)
            else:
                self._send_message(text)

    def action_cancel_stream(self) -> None:
        """Ctrl+C 中断流式输出。"""
        if self.is_streaming:
            self.is_streaming = False
            if self.current_worker:
                self.current_worker.cancel()
            self.query_one("#status-text", Static).update("已中断")
            self.query_one(ChatLog).render_system("流式输出已中断")
        else:
            self.exit()

    def action_new_session(self) -> None:
        """Ctrl+N 新建会话。"""
        if self.is_streaming:
            self.notify("请先中断当前流式输出", severity="warning")
            return

        # 清空 thread
        self.client.thread_id = None
        self.client.run_id = None

        # 清空 UI
        chat_log = self.query_one(ChatLog)
        chat_log.clear_conversation()
        chat_log.render_system("已创建新会话")

        self.query_one(ThinkingPanel).clear_trace()
        self.query_one(SourcePanel).clear_results()

        # 清除活跃会话标记（新会话在首次发消息时创建）
        self.session_store.clear_active()

        self.query_one("#status-text", Static).update("新会话")
        self.query_one(ChatInput).focus()

    def action_toggle_theme(self) -> None:
        """Ctrl+T 切换主题。"""
        if self.theme == "deepsearch-dark":
            self.theme = "deepsearch-light"
        else:
            self.theme = "deepsearch-dark"

    def action_toggle_sidebar(self) -> None:
        """Ctrl+H 切换侧栏显示。"""
        self._sidebar_visible = not self._sidebar_visible
        side_panel = self.query_one("#side-panel")
        side_panel.display = self._sidebar_visible

    # === 消息发送与流式消费 ===

    def _send_message(self, text: str) -> None:
        """发送消息并启动流式消费 worker。"""
        # 渲染用户消息
        self.query_one(ChatLog).render_user_message(text)

        # 更新状态
        self.is_streaming = True
        self.query_one("#status-text", Static).update("思考中...")

        # 启动后台 worker 消费 SSE 流
        self.current_worker = self.run_worker(
            self._stream_response(text),
            exclusive=True,
        )

    def _resume_run(self, resume_value: Any) -> None:
        """恢复被中断的 run。"""
        # 渲染用户选择
        self.query_one(ChatLog).render_user_message(f"选择: {resume_value}")

        self.is_streaming = True
        self.query_one("#status-text", Static).update("恢复中...")

        self.current_worker = self.run_worker(
            self._stream_resume(resume_value),
            exclusive=True,
        )

    @work(exclusive=True)
    async def _stream_response(self, user_input: str) -> None:
        """在 worker 中消费 SSE 流。

        这个方法在 Textual 的 asyncio 事件循环中运行，
        可以直接操作 UI widget。
        """
        try:
            async for event in self.client.stream_message(user_input):
                if not self.is_streaming:
                    break
                if self.event_bridge:
                    await self.event_bridge.dispatch(event)

        except Exception as e:
            logger.exception("stream error: %s", e)
            self.query_one(ChatLog).render_error(f"连接错误: {e}")
        finally:
            self.is_streaming = False
            self.query_one("#status-text", Static).update("就绪")
            self.query_one(ChatInput).focus()

            # 更新会话存储
            self._record_session(user_input)

    def _record_session(self, first_message: str) -> None:
        """在 _stream_response 完成后记录会话到 SessionStore。"""
        thread_id = self.client.thread_id
        if not thread_id:
            return

        if not self.session_store.get_active():
            self.session_store.add_session(
                thread_id,
                SessionStore.generate_title(first_message),
            )
        self.session_store.set_active(thread_id)
        self.session_store.update_last_active(thread_id)
        self.session_store.save()

    @work(exclusive=True)
    async def _stream_resume(self, resume_value: Any) -> None:
        """在 worker 中消费 resume SSE 流。"""
        try:
            async for event in self.client.resume(resume_value):
                if not self.is_streaming:
                    break
                if self.event_bridge:
                    await self.event_bridge.dispatch(event)

        except Exception as e:
            logger.exception("resume error: %s", e)
            self.query_one(ChatLog).render_error(f"恢复错误: {e}")
        finally:
            self.is_streaming = False
            self.query_one("#status-text", Static).update("就绪")
            self.query_one(ChatInput).focus()

    async def on_unmount(self) -> None:
        """应用退出时清理资源。"""
        await self.client.close()
