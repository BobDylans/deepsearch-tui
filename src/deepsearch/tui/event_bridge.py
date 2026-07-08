"""SSE 事件 → UI 渲染分发桥接。

这个模块负责将 SSE 事件解析后路由到对应的 TUI Widget。

事件分发规则（参考 SSE 对接文档 + family-agent envelope）::

    messages/partial  → ChatLog.render_ai_chunk()    # 流式 AI 回复
    messages/complete → ChatLog.render_ai_complete()  # 完整 AI 回复
    custom (thinking envelope) → ThinkingPanel.update_trace()
    custom (retrieval_result) → SourcePanel.render_results()
    custom (telemetry) → debug log
    values → 内部状态对齐
    interrupt → ChatLog.render_interrupt() + 设置中断模式
    error → ChatLog.render_error()
"""

from __future__ import annotations

import logging
from typing import Any

from deepsearch.tui.client import SSEEvent
from deepsearch.tui.widgets.chat_log import ChatLog
from deepsearch.tui.widgets.source_panel import SourcePanel
from deepsearch.tui.widgets.thinking_panel import ThinkingPanel

logger = logging.getLogger(__name__)


class EventBridge:
    """SSE 事件到 UI 渲染的分发器。

    将 LangGraph SSE 事件按类型路由到对应的 TUI Widget，
    处理 subgraph 命名空间、增量合并、状态对齐等细节。
    """

    def __init__(
        self,
        chat_log: ChatLog,
        thinking_panel: ThinkingPanel,
        source_panel: SourcePanel,
    ):
        self.chat_log = chat_log
        self.thinking_panel = thinking_panel
        self.source_panel = source_panel

        # 是否处于 interrupt 等待状态
        self.is_interrupted: bool = False
        # 当前 interrupt 的选项列表
        self.interrupt_options: list[dict[str, str]] = []

    async def dispatch(self, event: SSEEvent) -> None:
        """分发一个 SSE 事件到对应的 UI 组件。

        主入口方法，按 event_type 路由。
        注意 event_type 可能带 subgraph 命名空间后缀。
        """
        # 去掉 subgraph 命名空间后缀，取基础事件类型
        # 例如 "custom|family-main:abc123" → "custom"
        base_type = event.event_type.split("|")[0]

        try:
            if base_type == "metadata":
                await self._handle_metadata(event.data)
            elif base_type in ("messages/partial", "messages"):
                await self._handle_message_chunk(event.data)
            elif base_type == "messages/complete":
                await self._handle_message_complete(event.data)
            elif base_type == "custom":
                await self._handle_custom(event.data)
            elif base_type == "values":
                await self._handle_values(event.data)
            elif base_type == "interrupt":
                await self._handle_interrupt(event.data)
            elif base_type == "error":
                await self._handle_error(event.data)
            elif base_type in ("updates", "tasks"):
                # 运行过程事件，调试模式下可展示
                logger.debug("SSE %s: %s", base_type, str(event.data)[:200])
            else:
                logger.debug("unhandled SSE event: %s", base_type)
        except Exception as e:
            logger.exception("error dispatching SSE event %s: %s", base_type, e)

    async def _handle_metadata(self, data: dict[str, Any]) -> None:
        """处理 metadata 事件（run 开始标记）。"""
        run_id = data.get("run_id", "")
        if run_id:
            logger.info("run started: %s", run_id)

    async def _handle_message_chunk(self, data: dict[str, Any]) -> None:
        """处理 messages/partial 事件（流式 AI 文本增量）。

        data 格式有两种可能：
        1. [message_chunk, metadata] — stream_mode="messages-tuple"
        2. message_chunk dict — 直接的 message dict
        """
        # 解析 message chunk
        if isinstance(data, list) and len(data) >= 1:
            msg_chunk = data[0]
        elif isinstance(data, dict):
            msg_chunk = data
        else:
            return

        msg_type = msg_chunk.get("type", "")

        # 只处理 AI 消息的文本增量
        if msg_type == "ai":
            content = msg_chunk.get("content", "")
            if content:
                self.chat_log.render_ai_chunk(content)

            # 检查是否有 tool_calls（AI 决定调用工具）
            tool_calls = msg_chunk.get("tool_calls", [])
            for tc in tool_calls:
                tool_name = tc.get("name", "unknown")
                tool_args = tc.get("args", {})
                self.chat_log.render_tool_call(tool_name, tool_args)

        elif msg_type == "tool":
            # 工具返回结果
            tool_name = msg_chunk.get("name", "unknown")
            content = msg_chunk.get("content", "")
            self.chat_log.render_tool_result(tool_name, content)

    async def _handle_message_complete(self, data: dict[str, Any]) -> None:
        """处理 messages/complete 事件（完整 AI 消息）。"""
        # 解析 message
        if isinstance(data, list) and len(data) >= 1:
            msg = data[0]
        elif isinstance(data, dict):
            msg = data
        else:
            return

        msg_type = msg.get("type", "")

        if msg_type == "ai":
            content = msg.get("content", "")
            if content:
                self.chat_log.render_ai_complete(content)

    async def _handle_custom(self, data: dict[str, Any]) -> None:
        """处理 custom 事件（thinking / retrieval_result / telemetry）。

        family-agent envelope 格式：
        - thinking: {type: "thinking", event_name: "thinking.phase_started", payload: {...}}
        - retrieval_result: {type: "custom", name: "retrieval_result", data: {...}}
        - telemetry: {type: "telemetry", event_name: "model.before", ...}
        """
        event_type = data.get("type", "")

        if event_type == "thinking":
            # thinking 事件 → ThinkingPanel
            self.thinking_panel.update_trace(data)

        elif event_type == "custom" and data.get("name") == "retrieval_result":
            # retrieval_result 事件 → SourcePanel
            payload = data.get("data", {})
            query = payload.get("query", "")
            results = payload.get("results", [])
            self.source_panel.render_results(query, results)

        elif event_type == "telemetry":
            # telemetry 事件，调试日志
            logger.debug("telemetry: %s", data.get("event_name", ""))

        else:
            logger.debug("custom event: type=%s", event_type)

    async def _handle_values(self, data: dict[str, Any]) -> None:
        """处理 values 事件（完整状态快照）。

        从 messages 列表做状态对齐：如果 ChatLog 当前行数
        少于 messages 数量，渲染缺失的历史消息。
        只在非流式状态做对齐，避免和流式渲染冲突。
        """
        if self.is_interrupted:
            return

        messages = data.get("messages", [])
        if not isinstance(messages, list) or not messages:
            return

        # 转换为统一格式
        formatted = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type", "")
            if msg_type in ("human", "user"):
                formatted.append({
                    "role": "user",
                    "content": msg.get("content", ""),
                    "tool_calls": [],
                })
            elif msg_type in ("ai", "assistant"):
                formatted.append({
                    "role": "ai",
                    "content": msg.get("content", ""),
                    "tool_calls": msg.get("tool_calls", []) or [],
                })

        if formatted:
            self.chat_log.render_history(formatted)

    async def _handle_interrupt(self, data: dict[str, Any]) -> None:
        """处理 interrupt 事件（阻塞式交互）。

        data 格式::
            {
                "value": {
                    "kind": "choice",
                    "title": "请选择检索范围",
                    "hint": "你可以选择搜索哪些知识库",
                    "options": [
                        {"label": "全部知识库", "value": "all"},
                        {"label": "仅技术文档", "value": "tech_docs"},
                    ]
                }
            }
        """
        # interrupt 数据可能在 data 本身或 data["value"] 中
        interrupt_data = data.get("value", data)

        title = interrupt_data.get("title", "需要你的选择")
        hint = interrupt_data.get("hint", "")
        options = interrupt_data.get("options", [])

        # 渲染到对话区
        self.chat_log.render_interrupt(title, hint, options)

        # 设置中断模式
        self.is_interrupted = True
        self.interrupt_options = options

    async def _handle_error(self, data: dict[str, Any]) -> None:
        """处理 error 事件。"""
        status_code = data.get("status_code", "")
        message = data.get("message", "未知错误")

        error_msg = f"[{status_code}] {message}" if status_code else message
        self.chat_log.render_error(error_msg)

    def reset_interrupt(self) -> None:
        """重置 interrupt 状态。"""
        self.is_interrupted = False
        self.interrupt_options = []
