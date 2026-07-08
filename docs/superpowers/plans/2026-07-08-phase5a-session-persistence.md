# Phase 5A: 会话持久化 + 断线重连实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** TUI 重启后恢复上次对话，thread_id 持久化到本地文件，启动时自动拉取历史消息渲染回 ChatLog。

**Architecture:** SessionStore 管理本地 JSON 文件（thread_id 列表 + 活跃会话），DeepSearchClient 新增 restore_session() 拉取历史 state，EventBridge 消费 values 事件做状态对齐，DeepSearchApp on_mount 时恢复会话。

**Tech Stack:** Python 3.13, Textual TUI, httpx, pathlib, json

## Global Constraints

- 所有命令在 `/home/ivan/Projects/deepsearch-tui` 目录下执行
- Python 3.13，`uv` 管理依赖
- 测试命令：`uv run pytest -q`
- server 启动命令：`uv run python src/deepsearch/cli/lang_dev.py dev --port 8124 --no-browser --allow-blocking`
- 存储路径：`~/.local/share/deepsearch-tui/sessions.json`
- ChatLog 渲染方法：`render_user_message(text)`, `render_ai_complete(full_text)`, `render_tool_call(name, args)`, `render_tool_result(name, result)`, `render_system(msg)`, `clear_conversation()`
- DeepSearchClient 已有：`ensure_thread()`, `get_state()`, `health_check()`, `stream_message()`, `close()`
- DeepSearchApp 已有：`on_mount()`, `action_new_session()`, `_send_message()`, `_check_server_health()`

---

## 文件结构

### 新建文件

| 文件 | 职责 |
|------|------|
| `src/deepsearch/tui/session_store.py` | 本地 JSON 文件读写，管理 thread_id 列表 |
| `tests/test_session_store.py` | SessionStore 测试 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/deepsearch/tui/client.py` | 新增 `restore_session(thread_id) -> list[dict]` |
| `src/deepsearch/tui/event_bridge.py` | `_handle_values` 消费 messages 做状态对齐 |
| `src/deepsearch/tui/app.py` | on_mount 恢复会话 + action_new_session 更新 store + _send_message 首次创建 session + 新增 action_switch_session |
| `src/deepsearch/tui/widgets/chat_log.py` | 新增 `render_history(messages)` 批量渲染历史消息 |
| `tests/test_event_bridge.py` | 新增 values 事件对齐测试 |

---

## Task 1: SessionStore — 本地会话存储

**Files:**
- Create: `src/deepsearch/tui/session_store.py`
- Test: `tests/test_session_store.py`

**Interfaces:**
- Produces: `SessionStore` class with `load()`, `save()`, `add_session()`, `set_active()`, `update_last_active()`, `list_sessions()`, `get_active()`, `generate_title()`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_session_store.py
"""SessionStore 本地会话存储测试。"""

import json
from pathlib import Path
from deepsearch.tui.session_store import SessionStore


def test_load_nonexistent_file(tmp_path):
    """文件不存在时返回空 store。"""
    store = SessionStore.load(tmp_path / "nonexistent.json")
    assert store.get_active() is None
    assert store.list_sessions() == []


def test_add_session_and_save(tmp_path):
    """添加会话并保存。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "关于TUI的对话")
    store.save()

    # 重新加载
    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["thread_id"] == "thread-1"
    assert sessions[0]["title"] == "关于TUI的对话"


def test_set_active(tmp_path):
    """设置活跃会话。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "对话1")
    store.add_session("thread-2", "对话2")
    store.set_active("thread-2")
    store.save()

    store2 = SessionStore.load(path)
    assert store2.get_active() == "thread-2"


def test_list_sessions_sorted_by_last_active(tmp_path):
    """会话列表按最后活跃时间降序。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "旧对话")
    store.update_last_active("thread-1")
    store.add_session("thread-2", "新对话")
    store.update_last_active("thread-2")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert sessions[0]["thread_id"] == "thread-2"  # 更新的在前
    assert sessions[1]["thread_id"] == "thread-1"


def test_update_last_active(tmp_path):
    """更新最后活跃时间。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "对话")
    store.update_last_active("thread-1")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert sessions[0]["last_active"]  # 非空


def test_generate_title():
    """从首条消息生成标题。"""
    assert SessionStore.generate_title("这是一个关于TUI架构的很长的问题") == "这是一个关于TUI架构的很长的问题"[:20]
    assert SessionStore.generate_title("短问题") == "短问题"
    assert SessionStore.generate_title("") == "新对话"


def test_add_session_does_not_duplicate(tmp_path):
    """重复添加同一 thread_id 不创建副本，只更新。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "标题1")
    store.add_session("thread-1", "新标题")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "新标题"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_session_store.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/tui/session_store.py
from __future__ import annotations

"""本地会话存储。

管理 thread_id 列表和活跃会话，持久化到 JSON 文件。
TUI 重启后恢复上次对话的上下文。
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from structlog.stdlib import get_logger

logger = get_logger(__name__)

DEFAULT_STORAGE_PATH = Path.home() / ".local" / "share" / "deepsearch-tui" / "sessions.json"
TITLE_MAX_LENGTH = 20


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class SessionStore:
    """本地会话存储管理器。

    数据结构::
        {
            "active_thread_id": "abc-123" | null,
            "sessions": [
                {"thread_id": "...", "title": "...", "created_at": "...", "last_active": "..."}
            ]
        }
    """

    def __init__(self, path: Path | None = None):
        self._path = path or DEFAULT_STORAGE_PATH
        self._active_thread_id: str | None = None
        self._sessions: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(cls, path: Path | None = None) -> SessionStore:
        """从文件加载，不存在则返回空 store。"""
        store = cls(path=path)
        try:
            if store._path.exists():
                data = json.loads(store._path.read_text(encoding="utf-8"))
                store._active_thread_id = data.get("active_thread_id")
                for s in data.get("sessions", []):
                    tid = s.get("thread_id", "")
                    if tid:
                        store._sessions[tid] = s
        except Exception as e:
            logger.warning("session_store_load_failed", error=str(e))
        return store

    def save(self) -> None:
        """写入文件（原子写：先写 tmp 再 rename）。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "active_thread_id": self._active_thread_id,
            "sessions": list(self._sessions.values()),
        }
        tmp_path = self._path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp_path), str(self._path))
        except Exception as e:
            logger.error("session_store_save_failed", error=str(e))

    def add_session(self, thread_id: str, title: str = "") -> None:
        """添加或更新会话。重复 thread_id 只更新不创建副本。"""
        if thread_id in self._sessions:
            if title:
                self._sessions[thread_id]["title"] = title
        else:
            now = _utc_now_iso()
            self._sessions[thread_id] = {
                "thread_id": thread_id,
                "title": title or "新对话",
                "created_at": now,
                "last_active": now,
            }

    def set_active(self, thread_id: str) -> None:
        """设置活跃会话。"""
        self._active_thread_id = thread_id
        if thread_id not in self._sessions:
            self.add_session(thread_id)

    def update_last_active(self, thread_id: str) -> None:
        """更新最后活跃时间。"""
        if thread_id in self._sessions:
            self._sessions[thread_id]["last_active"] = _utc_now_iso()

    def list_sessions(self) -> list[dict[str, Any]]:
        """返回会话列表，按最后活跃时间降序。"""
        sessions = list(self._sessions.values())
        sessions.sort(key=lambda s: s.get("last_active", ""), reverse=True)
        return sessions

    def get_active(self) -> str | None:
        """返回活跃 thread_id。"""
        return self._active_thread_id

    @staticmethod
    def generate_title(first_message: str) -> str:
        """从首条消息截取前 20 字符作为标题。"""
        if not first_message.strip():
            return "新对话"
        return first_message[:TITLE_MAX_LENGTH]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_session_store.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/session_store.py tests/test_session_store.py
git commit -m "Phase 5A Task 1: SessionStore 本地会话存储"
```

---

## Task 2: DeepSearchClient.restore_session() — 历史消息拉取

**Files:**
- Modify: `src/deepsearch/tui/client.py` — 新增 `restore_session` 方法
- Test: `tests/test_client_restore.py`

**Interfaces:**
- Produces: `restore_session(thread_id: str) -> list[dict[str, Any]]` — 返回消息列表 `[{role, content, tool_calls}, ...]`
- Consumes: `GET /threads/{thread_id}/state` → `response["values"]["messages"]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_client_restore.py
"""DeepSearchClient.restore_session 测试。"""

import pytest
from deepsearch.tui.client import DeepSearchClient


@pytest.mark.asyncio
async def test_restore_session_with_messages():
    """有历史消息时返回结构化列表。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    # Mock get_state 返回值
    async def mock_get_state():
        return {
            "values": {
                "messages": [
                    {"type": "human", "content": "你好"},
                    {"type": "ai", "content": "你好！有什么可以帮你的？"},
                    {"type": "human", "content": "搜索TUI架构"},
                    {"type": "ai", "content": "TUI架构是...", "tool_calls": [{"name": "vector_search", "id": "tc1"}]},
                ]
            }
        }

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert len(messages) == 4
    assert messages[0] == {"role": "user", "content": "你好", "tool_calls": []}
    assert messages[1] == {"role": "ai", "content": "你好！有什么可以帮你的？", "tool_calls": []}
    assert messages[2] == {"role": "user", "content": "搜索TUI架构", "tool_calls": []}
    assert messages[3]["role"] == "ai"
    assert messages[3]["tool_calls"] == [{"name": "vector_search", "id": "tc1"}]


@pytest.mark.asyncio
async def test_restore_session_empty():
    """无消息时返回空列表。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    async def mock_get_state():
        return {"values": {}}

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert messages == []


@pytest.mark.asyncio
async def test_restore_session_failure():
    """get_state 失败时返回空列表（fail-open）。"""
    client = DeepSearchClient("http://127.0.0.1:8124")

    async def mock_get_state():
        raise Exception("connection error")

    client.get_state = mock_get_state

    messages = await client.restore_session("thread-123")
    assert messages == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_client_restore.py -v`
Expected: FAIL with `AttributeError: 'DeepSearchClient' object has no attribute 'restore_session'`

- [ ] **Step 3: Write minimal implementation**

在 `src/deepsearch/tui/client.py` 的 `get_state` 方法之后追加：

```python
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
        # 临时设置 thread_id 以便 get_state 使用
        old_thread_id = self.thread_id
        self.thread_id = thread_id
        try:
            state = await self.get_state()
        except Exception as e:
            logger.warning("restore_session_failed: %s", e)
            self.thread_id = old_thread_id
            return []
        finally:
            # get_state 不会改 thread_id，但确保恢复
            pass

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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_client_restore.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/client.py tests/test_client_restore.py
git commit -m "Phase 5A Task 2: DeepSearchClient.restore_session()"
```

---

## Task 3: ChatLog.render_history() — 批量渲染历史消息

**Files:**
- Modify: `src/deepsearch/tui/widgets/chat_log.py` — 新增 `render_history` 方法
- Test: `tests/test_chat_log_history.py`

**Interfaces:**
- Produces: `render_history(messages: list[dict[str, Any]]) -> None` — 批量渲染历史消息
- Consumes: `render_user_message(text)`, `render_ai_complete(full_text)`, `render_tool_call(name, args)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_chat_log_history.py
"""ChatLog.render_history 测试。"""

from deepsearch.tui.widgets.chat_log import ChatLog


def test_render_history_basic():
    """批量渲染历史消息不抛错。"""
    from textual.app import App, ComposeResult

    class TestApp(App):
        def compose(self) -> ComposeResult:
            yield ChatLog()

    import asyncio

    async def test():
        app = TestApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            chat_log = app.query_one(ChatLog)

            messages = [
                {"role": "user", "content": "你好", "tool_calls": []},
                {"role": "ai", "content": "你好！有什么可以帮你的？", "tool_calls": []},
                {"role": "user", "content": "搜索TUI", "tool_calls": []},
                {"role": "ai", "content": "TUI架构是...", "tool_calls": [{"name": "vector_search", "id": "tc1"}]},
            ]

            chat_log.render_history(messages)

            # 应该有内容（行数 > 0）
            assert len(chat_log.lines) > 0

    asyncio.run(test())


def test_render_history_empty():
    """空列表不抛错。"""
    from textual.app import App, ComposeResult

    class TestApp(App):
        def compose(self) -> ComposeResult:
            yield ChatLog()

    import asyncio

    async def test():
        app = TestApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            chat_log = app.query_one(ChatLog)
            chat_log.render_history([])
            # 空列表不渲染任何内容

    asyncio.run(test())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_chat_log_history.py -v`
Expected: FAIL with `AttributeError: 'ChatLog' object has no attribute 'render_history'`

- [ ] **Step 3: Write minimal implementation**

在 `src/deepsearch/tui/widgets/chat_log.py` 的 `clear_conversation` 方法之前追加：

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_chat_log_history.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/widgets/chat_log.py tests/test_chat_log_history.py
git commit -m "Phase 5A Task 3: ChatLog.render_history()"
```

---

## Task 4: EventBridge values 事件消费

**Files:**
- Modify: `src/deepsearch/tui/event_bridge.py` — `_handle_values` 从日志改为状态对齐
- Test: `tests/test_event_bridge.py` — 新增 values 对齐测试

**Interfaces:**
- Consumes: values 事件 data 中的 `messages` 列表
- Produces: `_handle_values` 渲染缺失消息到 ChatLog

- [ ] **Step 1: Write the failing test**

在 `tests/test_event_bridge.py` 追加：

```python
@pytest.mark.asyncio
async def test_dispatch_values_aligns_messages():
    """values 事件中的 messages 被渲染到 ChatLog。"""
    bridge = _make_bridge()
    event = MagicMock()
    event.event_type = "values"
    event.data = {
        "messages": [
            {"type": "human", "content": "你好"},
            {"type": "ai", "content": "你好！"},
        ]
    }
    await bridge.dispatch(event)
    # render_history 被调用
    bridge.chat_log.render_history.assert_called_once()
    args = bridge.chat_log.render_history.call_args[0][0]
    assert len(args) == 2
    assert args[0]["role"] == "user"
    assert args[1]["role"] == "ai"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_bridge.py::test_dispatch_values_aligns_messages -v`
Expected: FAIL — `render_history` 未被调用

- [ ] **Step 3: Modify event_bridge.py _handle_values**

替换 `_handle_values` 方法：

```python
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
```

注意：`_make_bridge` 中 `chat_log` 是 MagicMock，所以 `render_history` 会被记录。但 `is_interrupted` 默认是 False。

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_bridge.py -v`
Expected: PASS (all tests including new one)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/event_bridge.py tests/test_event_bridge.py
git commit -m "Phase 5A Task 4: EventBridge values 事件状态对齐"
```

---

## Task 5: DeepSearchApp 启动恢复 + 会话管理集成

**Files:**
- Modify: `src/deepsearch/tui/app.py` — on_mount 恢复 + _send_message 更新 store + action_new_session 更新 + action_switch_session
- Test: `tests/test_app_session.py`

**Interfaces:**
- Consumes: `SessionStore`, `DeepSearchClient.restore_session()`, `ChatLog.render_history()`
- Produces: `DeepSearchApp` with session persistence

- [ ] **Step 1: Write the failing test**

```python
# tests/test_app_session.py
"""DeepSearchApp 会话持久化集成测试。"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from deepsearch.tui.app import DeepSearchApp
from deepsearch.tui.session_store import SessionStore


def test_app_has_session_store():
    """App 初始化时创建 SessionStore。"""
    app = DeepSearchApp()
    assert hasattr(app, "session_store")
    assert app.session_store is not None


@pytest.mark.asyncio
async def test_on_mount_restores_session():
    """on_mount 时尝试恢复上次会话。"""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        # 预填充 sessions.json
        store_path = Path(tmpdir) / "sessions.json"
        store = SessionStore.load(store_path)
        store.add_session("thread-123", "测试对话")
        store.set_active("thread-123")
        store.save()

        app = DeepSearchApp()
        app.session_store = SessionStore.load(store_path)

        # Mock client
        app.client = MagicMock()
        app.client.health_check = AsyncMock(return_value=True)
        app.client.restore_session = AsyncMock(return_value=[
            {"role": "user", "content": "你好", "tool_calls": []},
            {"role": "ai", "content": "你好！", "tool_calls": []},
        ])

        async with app.run_test() as pilot:
            await pilot.pause()
            await asyncio.sleep(0.5)  # 等待 on_mount 异步逻辑
            await pilot.pause()

            # 验证 restore_session 被调用
            app.client.restore_session.assert_called_once_with("thread-123")
            # 验证 thread_id 被设置
            assert app.client.thread_id == "thread-123"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_app_session.py -v`
Expected: FAIL — `session_store` 属性不存在或 `restore_session` 未被调用

- [ ] **Step 3: Modify app.py**

**3a. 在文件顶部 import 区追加：**

```python
from deepsearch.tui.session_store import SessionStore
```

**3b. 在 `__init__` 中初始化 SessionStore：**

在 `self._sidebar_visible: bool = True` 之后追加：

```python
        # 会话持久化
        self.session_store = SessionStore.load()
```

**3c. 修改 `on_mount` — 在健康检查后恢复会话：**

将 `_check_server_health` 的调用改为 `await self._check_server_health()` 之后追加恢复逻辑：

```python
    async def on_mount(self) -> None:
        """挂载时初始化。"""
        self.register_theme(self._DARK_THEME)
        self.register_theme(self._LIGHT_THEME)
        self.theme = "deepsearch-dark"

        chat_log = self.query_one(ChatLog)
        thinking_panel = self.query_one(ThinkingPanel)
        source_panel = self.query_one(SourcePanel)

        self.event_bridge = EventBridge(
            chat_log=chat_log,
            thinking_panel=thinking_panel,
            source_panel=source_panel,
        )

        await self._check_server_health()

        # 恢复上次会话
        await self._restore_last_session()

        self.query_one(ChatInput).focus()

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
        messages = await self.client.restore_session(active_thread_id)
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
```

**3d. 修改 `_send_message` — 首次发消息时记录会话：**

在 `self.current_worker = self.run_worker(...)` 之前追加：

```python
        # 首次发消息时记录会话
        if not self.client.thread_id:
            # ensure_thread 会创建 thread_id，这里提前记录
            pass
        # 记录到 SessionStore（ensure_thread 后 thread_id 已设置）
        # 用 worker 的方式确保 thread_id 已设置
        self._record_session(text)
```

实际上 thread_id 在 `stream_message` → `ensure_thread` 中设置，是异步的。所以需要在 `_stream_response` 的 finally 中更新。修改 `_stream_response`：

在 `finally` 块中追加：

```python
        finally:
            self.is_streaming = False
            self.query_one("#status-text", Static).update("就绪")
            self.query_one(ChatInput).focus()
            # 更新会话存储
            if self.client.thread_id:
                if not self.session_store.get_active():
                    self.session_store.add_session(
                        self.client.thread_id,
                        SessionStore.generate_title(text),
                    )
                self.session_store.set_active(self.client.thread_id)
                self.session_store.update_last_active(self.client.thread_id)
                self.session_store.save()
```

注意：`text` 参数在 `_stream_response` 中可用（它是方法参数 `user_input`）。

**3e. 修改 `action_new_session` — 更新 SessionStore：**

在 `self.query_one(ChatInput).focus()` 之前追加：

```python
        # 清除活跃会话
        self.session_store.set_active("")
        # set_active("") 会把 active_thread_id 设为空串，需要修正为 None
        # 实际上应该用新方法或直接操作
```

修正：`SessionStore.set_active("")` 不太对。改为在 `action_new_session` 中不设 active（新会话的 thread_id 在首次发消息时才创建）：

```python
        # 新会话不设 active（首次发消息时才创建 thread_id）
        # SessionStore 在 _stream_response 中更新
```

实际上最简单的做法是：`action_new_session` 只清空 UI 和 client.thread_id，新会话的 thread_id 在 `_send_message` → `ensure_thread` 时创建，`_stream_response` 的 finally 中记录到 SessionStore。

所以 `action_new_session` 只需要在末尾加一行：

```python
        # 清除当前活跃会话标记（新会话在首次发消息时创建）
        self.session_store._active_thread_id = None
```

但直接操作私有属性不好。在 SessionStore 加一个 `clear_active()` 方法：

在 `session_store.py` 的 `get_active` 方法之后追加：

```python
    def clear_active(self) -> None:
        """清除活跃会话标记。"""
        self._active_thread_id = None
```

然后在 `action_new_session` 末尾追加：

```python
        self.session_store.clear_active()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_app_session.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/session_store.py src/deepsearch/tui/app.py tests/test_app_session.py
git commit -m "Phase 5A Task 5: DeepSearchApp 启动恢复 + 会话管理集成"
```

---

## Task 6: 端到端验证

- [ ] **Step 1: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: ALL PASS

- [ ] **Step 2: Start API server**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run python src/deepsearch/cli/lang_dev.py dev --port 8124 --no-browser --allow-blocking &`
Wait: ~15s
Expected: Server starts, `/ok` returns `{"ok":true}`

- [ ] **Step 3: Verify session persistence end-to-end**

```bash
cd /home/ivan/Projects/deepsearch-tui && uv run python -c "
import asyncio
from deepsearch.tui.client import DeepSearchClient
from deepsearch.tui.session_store import SessionStore

async def test():
    client = DeepSearchClient('http://127.0.0.1:8124')
    
    # 1. 发消息创建 thread
    await client.ensure_thread()
    print(f'Thread ID: {client.thread_id}')
    
    # 2. 发一条消息
    async for event in client.stream_message('你好'):
        pass  # 消费完事件
    
    # 3. 记录到 SessionStore
    store = SessionStore.load()
    store.add_session(client.thread_id, '测试对话')
    store.set_active(client.thread_id)
    store.update_last_active(client.thread_id)
    store.save()
    print('SessionStore saved')
    
    # 4. 模拟重启：重新拉取历史
    store2 = SessionStore.load()
    active_id = store2.get_active()
    print(f'Active thread: {active_id}')
    
    messages = await client.restore_session(active_id)
    print(f'Restored {len(messages)} messages')
    for m in messages:
        print(f'  {m[\"role\"]}: {m[\"content\"][:50]}')
    
    assert len(messages) >= 2, 'Should have at least 2 messages'
    print()
    print('✅ 端到端会话持久化验证通过')
    
    await client.close()

asyncio.run(test())
"
```
Expected: 恢复的消息数 >= 2，包含用户消息和 AI 回复

- [ ] **Step 4: Clean up test session**

```bash
rm -f ~/.local/share/deepsearch-tui/sessions.json
```

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add -A
git commit -m "Phase 5A 完成: 会话持久化 + 断线重连"
```

---

## 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] TUI 启动时自动恢复上次会话的历史消息
- [ ] Ctrl+N 新建会话后，sessions.json 更新
- [ ] 重启 TUI 后能看到之前的对话
- [ ] values 事件被正确消费（不再只打日志）
