"""LangGraph API SSE client 封装。

这个模块封装了与 LangGraph API server 的 HTTP/SSE 交互，
提供流式消息发送和 interrupt 恢复能力。

核心协议参考: docs/runtime/runtime-sse-middleware-integration.md
- stream_mode: ["values", "messages", "custom"] 最小集
- messages: 实时 AI 回复 token 流
- custom: UI 卡片 / analytics / thinking_trace
- values: 完整状态快照，用于最终对齐
- interrupt: 阻塞式交互，走 command.resume 恢复
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

import httpx

logger = logging.getLogger(__name__)


@dataclass
class SSEEvent:
    """解析后的 SSE 事件。

    字段说明：
    - event_type: SSE 事件名（如 "messages/partial", "custom", "values"）
      注意 subgraph 事件会带命名空间后缀，如 "custom|family-main:abc123"
    - data: 事件 payload（已 JSON 反序列化）
    - raw_line: 原始 data 行文本（调试用）
    """

    event_type: str
    data: dict[str, Any]
    raw_line: str = ""


class DeepSearchClient:
    """LangGraph API SSE client。

    封装了 thread 管理、流式消息发送、interrupt 恢复、状态查询。

    使用方式::

        client = DeepSearchClient("http://127.0.0.1:8123")
        async for event in client.stream_message("你好"):
            print(event.event_type, event.data)
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8123"):
        # 基础 URL，不带尾部斜杠
        self.base_url = base_url.rstrip("/")
        # 当前线程 ID，首次发消息时自动创建
        self.thread_id: str | None = None
        # assistant_id 对应 langgraph.json 中注册的 graph 名
        self.assistant_id = "deepsearch_main"
        # 当前 run_id，从 metadata 事件中提取
        self.run_id: str | None = None
        # HTTP client 复用（长超时，LLM 可能需要较长时间响应）
        self._http_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """获取复用的 HTTP client。"""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(300.0, connect=10.0),
            )
        return self._http_client

    async def close(self) -> None:
        """关闭 HTTP client，释放资源。"""
        if self._http_client and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    async def ensure_thread(self) -> str:
        """确保 thread 存在，不存在则创建。

        LangGraph API 的 thread 是对话的持久化单元，
        同一 thread_id 下的消息共享上下文。
        """
        if self.thread_id:
            return self.thread_id

        client = await self._get_client()
        resp = await client.post(
            f"{self.base_url}/threads",
            json={},  # 空元数据，API 要求 JSON body
        )
        resp.raise_for_status()
        self.thread_id = resp.json()["thread_id"]
        logger.info("created thread: %s", self.thread_id)
        return self.thread_id

    async def stream_message(
        self,
        user_input: str,
        *,
        input_extras: dict[str, Any] | None = None,
    ) -> AsyncGenerator[SSEEvent, None]:
        """发送用户消息并流式接收 SSE 事件。

        参数:
            user_input: 用户输入文本
            input_extras: 额外的 input 字段（如 family_id, user_id 等）

        生成:
            SSEEvent 对象，按 SSE 帧顺序产出
        """
        thread_id = await self.ensure_thread()
        url = f"{self.base_url}/threads/{thread_id}/runs/stream"

        # 构造 input payload
        input_data: dict[str, Any] = {
            "messages": [{"role": "user", "content": user_input}],
        }
        if input_extras:
            input_data.update(input_extras)

        payload = {
            "assistant_id": self.assistant_id,
            "input": input_data,
            # 最小 stream_mode 集：messages 实时回复 + custom 思维/UI + values 状态对齐
            "stream_mode": ["values", "messages", "custom"],
            # 开启子图事件冒泡，确保能收到 subagent 的 thinking/analytics
            "stream_subgraphs": True,
            # 断线时取消 run，避免僵尸进程
            "on_disconnect": "cancel",
        }

        client = await self._get_client()
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                logger.error("SSE stream failed: %d %s", resp.status_code, body)
                yield SSEEvent(
                    event_type="error",
                    data={
                        "status_code": resp.status_code,
                        "message": body.decode("utf-8", errors="replace"),
                    },
                )
                return

            async for event in self._parse_sse_stream(resp):
                yield event

    async def resume(
        self,
        resume_value: Any,
    ) -> AsyncGenerator[SSEEvent, None]:
        """interrupt 恢复。

        当 agent 通过 interrupt 阻塞等待用户选择时，
        用 command.resume 提交用户的选择。

        注意：resume 不是发送一条新消息，而是恢复被中断的 run。
        """
        thread_id = await self.ensure_thread()
        url = f"{self.base_url}/threads/{thread_id}/runs/stream"

        payload = {
            "assistant_id": self.assistant_id,
            "command": {"resume": resume_value},
            "stream_mode": ["values", "messages", "custom"],
            "stream_subgraphs": True,
        }

        client = await self._get_client()
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                logger.error("resume failed: %d %s", resp.status_code, body)
                yield SSEEvent(
                    event_type="error",
                    data={
                        "status_code": resp.status_code,
                        "message": body.decode("utf-8", errors="replace"),
                    },
                )
                return

            async for event in self._parse_sse_stream(resp):
                yield event

    async def get_state(self) -> dict[str, Any]:
        """获取当前线程状态。

        用于断线重连后的状态对齐。
        参考 SSE 对接文档：/state.values.messages 是最终真相。
        """
        if not self.thread_id:
            return {}

        client = await self._get_client()
        resp = await client.get(f"{self.base_url}/threads/{self.thread_id}/state")
        resp.raise_for_status()
        return resp.json()

    async def restore_session(self, thread_id: str) -> list[dict[str, Any]]:
        """恢复历史会话消息。

        从 LangGraph API 拉取 thread 的完整 state，
        提取 messages 列表并格式化为统一结构。

        Args:
            thread_id: 要恢复的 thread ID

        Returns:
            [{"role": "user"|"ai", "content": str, "tool_calls": list}, ...]
            失败时返回空列表（fail-open）。
        """
        old_thread_id = self.thread_id
        self.thread_id = thread_id
        try:
            state = await self.get_state()
        except Exception as e:
            logger.warning("restore_session_failed: %s", e)
            return []
        finally:
            self.thread_id = old_thread_id

        values = state.get("values", {}) if isinstance(state, dict) else {}
        raw_messages = values.get("messages", [])
        if not isinstance(raw_messages, list):
            return []

        result = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type", "")
            if msg_type in ("human", "user"):
                result.append({
                    "role": "user",
                    "content": msg.get("content", ""),
                    "tool_calls": [],
                })
            elif msg_type in ("ai", "assistant"):
                result.append({
                    "role": "ai",
                    "content": msg.get("content", ""),
                    "tool_calls": msg.get("tool_calls", []) or [],
                })
            # 忽略 tool/system 类型消息（不渲染到 ChatLog）

        return result

    async def health_check(self) -> bool:
        """检查 API server 是否可达。"""
        try:
            client = await self._get_client()
            resp = await client.get(f"{self.base_url}/ok", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def _parse_sse_stream(
        self,
        resp: httpx.Response,
    ) -> AsyncGenerator[SSEEvent, None]:
        """解析 SSE 流。

        SSE 协议格式：
            event: <event_type>\r\n
            data: <json_payload>\r\n
            \r\n

        注意：event 行可能带 subgraph 命名空间后缀，
        如 "custom|family-main:abc123"，需要保留完整字符串。
        """
        event_type: str | None = None
        data_lines: list[str] = []

        async for line in resp.aiter_lines():
            line = line.rstrip("\r\n")

            if line.startswith("event: "):
                event_type = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
            elif line == "":
                # 空行 = 一帧结束
                if event_type and data_lines:
                    raw_data = "\n".join(data_lines)
                    try:
                        data = json.loads(raw_data)
                    except json.JSONDecodeError:
                        logger.warning("failed to parse SSE data: %s", raw_data[:200])
                        data = {"raw": raw_data}

                    # 从 metadata 事件中提取 run_id
                    if event_type == "metadata" and "run_id" in data:
                        self.run_id = data["run_id"]

                    yield SSEEvent(
                        event_type=event_type,
                        data=data,
                        raw_line=raw_data,
                    )

                event_type = None
                data_lines = []
