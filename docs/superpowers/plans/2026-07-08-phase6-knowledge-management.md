# Phase 6: 多知识库管理实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** TUI 内管理知识库（索引/列表/删除），通过斜杠命令操作。

**Architecture:** 新建 `commands.py` 处理斜杠命令，修改 `app.py` 拦截 `/` 开头的输入，索引用 `asyncio.to_thread` 包装同步 indexer。

**Tech Stack:** Python 3.13, Textual TUI, asyncio, ChromaDB

## Global Constraints

- 所有命令在 `/home/ivan/Projects/deepsearch-tui` 目录下执行
- Python 3.13，`uv` 管理依赖
- 测试命令：`uv run pytest -q`
- `DocumentIndexer` 在 `src/deepsearch/services/rag/indexer.py`，已有 `index_file`/`index_directory`
- `RAGClient` 在 `src/deepsearch/services/rag/client.py`，已有 `list_collections`/`delete_collection`
- `ChatLog` 有 `render_system(msg)` 方法
- `DeepSearchApp` 在 `src/deepsearch/tui/app.py`，有 `query_one(ChatLog)` 和 `notify()`
- `on_chat_input_submitted` 在 app.py 行 208，当前直接调 `_send_message(text)`

---

## 文件结构

### 新建文件

| 文件 | 职责 |
|------|------|
| `src/deepsearch/tui/commands.py` | 斜杠命令处理器 |
| `tests/test_commands.py` | 命令解析测试 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/deepsearch/tui/app.py` | `on_chat_input_submitted` 加斜杠命令拦截 |
| `pyproject.toml` | 加 `pdf` optional dependency |

---

## Task 1: 斜杠命令处理器

**Files:**
- Create: `src/deepsearch/tui/commands.py`
- Test: `tests/test_commands.py`

**Interfaces:**
- Produces: `parse_command(text: str) -> tuple[str, list[str]] | None` — 解析 `/cmd args...`
- Produces: `COMMANDS: dict[str, str]` — 命令名 → 描述
- Produces: `async def handle_command(text: str, app: DeepSearchApp) -> bool` — 执行命令，返回 True 表示已处理

- [ ] **Step 1: Write the failing test**

```python
# tests/test_commands.py
"""斜杠命令解析测试。"""

import pytest
from unittest.mock import MagicMock, AsyncMock
from deepsearch.tui.commands import parse_command, COMMANDS, handle_command


def test_parse_command_index():
    """解析 /index 命令。"""
    cmd, args = parse_command("/index ./docs/api.md api_docs")
    assert cmd == "index"
    assert args == ["./docs/api.md", "api_docs"]


def test_parse_command_collections():
    """解析 /collections 命令（无参数）。"""
    cmd, args = parse_command("/collections")
    assert cmd == "collections"
    assert args == []


def test_parse_command_delete():
    """解析 /delete 命令。"""
    cmd, args = parse_command("/delete old_docs")
    assert cmd == "delete"
    assert args == ["old_docs"]


def test_parse_command_help():
    """解析 /help 命令。"""
    cmd, args = parse_command("/help")
    assert cmd == "help"
    assert args == []


def test_parse_command_not_a_command():
    """非斜杠开头的输入返回 None。"""
    assert parse_command("你好") is None
    assert parse_command("/ unknown") is None  # 未知命令
    assert parse_command("") is None


def test_commands_dict_has_all():
    """COMMANDS 字典包含所有命令。"""
    assert "index" in COMMANDS
    assert "collections" in COMMANDS
    assert "delete" in COMMANDS
    assert "help" in COMMANDS


@pytest.mark.asyncio
async def test_handle_command_help():
    """/help 渲染命令列表到 ChatLog。"""
    app = MagicMock()
    chat_log = MagicMock()
    app.query_one.return_value = chat_log

    result = await handle_command("/help", app)
    assert result is True
    # render_system 被调用
    chat_log.render_system.assert_called_once()
    rendered_text = chat_log.render_system.call_args[0][0]
    assert "index" in rendered_text
    assert "collections" in rendered_text


@pytest.mark.asyncio
async def test_handle_command_not_a_command():
    """非命令返回 False。"""
    app = MagicMock()
    result = await handle_command("你好", app)
    assert result is False


@pytest.mark.asyncio
async def test_handle_command_index_missing_args():
    """/index 参数不足时提示用法。"""
    app = MagicMock()
    chat_log = MagicMock()
    app.query_one.return_value = chat_log

    result = await handle_command("/index", app)
    assert result is True
    chat_log.render_system.assert_called_once()
    assert "用法" in chat_log.render_system.call_args[0][0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_commands.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/tui/commands.py
from __future__ import annotations

"""TUI 斜杠命令处理器。

支持的命令：
  /index <path> <collection>   索引文件/目录到知识库
  /collections                 列出所有知识库
  /delete <collection>         删除知识库
  /help                        显示可用命令
"""

import asyncio
import os
from typing import Any

from structlog.stdlib import get_logger

logger = get_logger(__name__)

# 命令描述
COMMANDS: dict[str, str] = {
    "index": "索引文件/目录到知识库。用法: /index <path> <collection>",
    "collections": "列出所有知识库",
    "delete": "删除知识库。用法: /delete <collection>",
    "help": "显示可用命令",
}


def parse_command(text: str) -> tuple[str, list[str]] | None:
    """解析斜杠命令。

    Returns:
        (command_name, args) 如果是有效命令，否则 None。
    """
    text = text.strip()
    if not text.startswith("/"):
        return None

    parts = text[1:].split()
    if not parts:
        return None

    cmd = parts[0].lower()
    if cmd not in COMMANDS:
        return None

    return cmd, parts[1:]


def _get_chat_log(app: Any) -> Any:
    """从 app 获取 ChatLog widget。"""
    return app.query_one("ChatLog") if hasattr(app, "query_one") else None


async def handle_command(text: str, app: Any) -> bool:
    """处理斜杠命令。

    Returns:
        True 如果是命令已处理，False 如果不是命令。
    """
    parsed = parse_command(text)
    if parsed is None:
        return False

    cmd, args = parsed
    chat_log = _get_chat_log(app)

    if cmd == "help":
        _render_help(chat_log)
        return True

    if cmd == "collections":
        await _handle_collections(chat_log, app)
        return True

    if cmd == "index":
        await _handle_index(chat_log, app, args)
        return True

    if cmd == "delete":
        await _handle_delete(chat_log, app, args)
        return True

    return False


def _render_help(chat_log: Any) -> None:
    """渲染命令列表。"""
    lines = ["可用命令:"]
    for name, desc in COMMANDS.items():
        lines.append(f"  /{name} — {desc}")
    lines.append("")
    lines.append("提示: 非 / 开头的输入将作为对话消息发送给 AI")
    if chat_log:
        chat_log.render_system("\n".join(lines))


async def _handle_collections(chat_log: Any, app: Any) -> None:
    """列出所有知识库。"""
    from deepsearch.services.rag.retriever import RetrievalService

    try:
        service = RetrievalService()
        collections = await asyncio.to_thread(service.list_collections)
    except Exception as e:
        if chat_log:
            chat_log.render_system(f"❌ 获取知识库列表失败: {e}")
        return

    if not collections:
        if chat_log:
            chat_log.render_system("当前没有知识库。\n用 /index <path> <collection> 创建知识库")
        return

    lines = [f"可用知识库（{len(collections)} 个）:"]
    for c in collections:
        lines.append(f"  📚 {c['name']}: {c['document_count']} 个文档块")
    if chat_log:
        chat_log.render_system("\n".join(lines))


async def _handle_index(chat_log: Any, app: Any, args: list[str]) -> None:
    """索引文件/目录到知识库。"""
    if len(args) < 2:
        if chat_log:
            chat_log.render_system("用法: /index <path> <collection>\n例如: /index ./docs api_docs")
        return

    path = os.path.abspath(args[0])
    collection = args[1]

    if not os.path.exists(path):
        if chat_log:
            chat_log.render_system(f"❌ 路径不存在: {path}")
        return

    from deepsearch.config import load_settings
    from deepsearch.services.rag.client import get_rag_client
    from deepsearch.services.rag.indexer import DocumentIndexer

    if app and hasattr(app, "notify"):
        app.notify(f"正在索引 {path} → {collection}...", timeout=3)

    try:
        settings = load_settings()
        rag = get_rag_client(settings)
        indexer = DocumentIndexer(rag, settings)

        if os.path.isfile(path):
            count = await asyncio.to_thread(indexer.index_file, path, collection)
            if chat_log:
                chat_log.render_system(f"✅ 索引完成: {path}\n  collection: {collection}\n  新增文档块: {count}")
        elif os.path.isdir(path):
            result = await asyncio.to_thread(indexer.index_directory, path, collection, None, True)
            if chat_log:
                chat_log.render_system(
                    f"✅ 索引完成: {path}\n"
                    f"  collection: {collection}\n"
                    f"  索引文件数: {result['file_count']}\n"
                    f"  新增文档块: {result['chunk_count']}\n"
                    f"  跳过文件数: {result['skipped']}"
                )
    except Exception as e:
        logger.error("index_command_failed", error=str(e), exc_info=True)
        if chat_log:
            chat_log.render_system(f"❌ 索引失败: {e}")


async def _handle_delete(chat_log: Any, app: Any, args: list[str]) -> None:
    """删除知识库。"""
    if not args:
        if chat_log:
            chat_log.render_system("用法: /delete <collection>")
        return

    collection = args[0]

    from deepsearch.config import load_settings
    from deepsearch.services.rag.client import get_rag_client

    try:
        settings = load_settings()
        rag = get_rag_client(settings)
        success = await asyncio.to_thread(rag.delete_collection, collection)
        if chat_log:
            if success:
                chat_log.render_system(f"✅ 已删除知识库: {collection}")
            else:
                chat_log.render_system(f"❌ 删除失败: {collection}（可能不存在）")
    except Exception as e:
        if chat_log:
            chat_log.render_system(f"❌ 删除失败: {e}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_commands.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/commands.py tests/test_commands.py
git commit -m "Phase 6 Task 1: 斜杠命令处理器"
```

---

## Task 2: App 集成 — on_chat_input_submitted 拦截斜杠命令

**Files:**
- Modify: `src/deepsearch/tui/app.py` — `on_chat_input_submitted` 加命令拦截
- Test: `tests/test_app_commands.py`

**Interfaces:**
- Consumes: `handle_command` from Task 1
- Produces: `on_chat_input_submitted` 先检查 `/` 开头，是命令则异步处理

- [ ] **Step 1: Write the failing test**

```python
# tests/test_app_commands.py
"""App 斜杠命令集成测试。"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from deepsearch.tui.app import DeepSearchApp
from deepsearch.tui.widgets.input_area import ChatInput


@pytest.mark.asyncio
async def test_slash_command_intercepted():
    """斜杠命令不走 _send_message。"""
    app = DeepSearchApp()
    app._send_message = MagicMock()

    with patch("deepsearch.tui.app.handle_command", new_callable=AsyncMock) as mock_handle:
        mock_handle.return_value = True

        event = ChatInput.Submitted(MagicMock(), text="/help")
        app.on_chat_input_submitted(event)

        mock_handle.assert_called_once()
        app._send_message.assert_not_called()


@pytest.mark.asyncio
async def test_normal_message_not_intercepted():
    """普通消息不走命令处理。"""
    app = DeepSearchApp()
    app._send_message = MagicMock()

    with patch("deepsearch.tui.app.handle_command", new_callable=AsyncMock) as mock_handle:
        mock_handle.return_value = False

        event = ChatInput.Submitted(MagicMock(), text="你好")
        app.on_chat_input_submitted(event)

        app._send_message.assert_called_once_with("你好")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_app_commands.py -v`
Expected: FAIL — `handle_command` 未被调用

- [ ] **Step 3: Modify app.py**

**3a. 在文件顶部 import 区追加：**

```python
from deepsearch.tui.commands import handle_command
```

**3b. 修改 `on_chat_input_submitted` — 在 `_send_message(text)` 之前加命令拦截：**

将当前的 `on_chat_input_submitted` 方法修改为：

```python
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
```

注意：方法签名从 `def` 改为 `async def`。

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_app_commands.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/app.py tests/test_app_commands.py
git commit -m "Phase 6 Task 2: App 集成斜杠命令拦截"
```

---

## Task 3: PDF 可选依赖 + 欢迎信息更新

**Files:**
- Modify: `pyproject.toml` — 加 `pdf` optional dependency
- Modify: `src/deepsearch/tui/app.py` — `_check_server_health` 欢迎信息加命令提示
- No new test (配置改动)

- [ ] **Step 1: Modify pyproject.toml**

在 `[project.optional-dependencies]` 中，`local-embedding` 之后追加：

```toml
pdf = [
    "pypdf>=4.0",
]
```

- [ ] **Step 2: Modify app.py welcome message**

在 `_check_server_health` 方法中，将 `render_system` 的内容修改为包含斜杠命令提示：

将：
```python
            self.query_one(ChatLog).render_system(
                f"已连接到 {self.client.base_url}\n输入问题开始对话。\n"
            )
```
替换为：
```python
            self.query_one(ChatLog).render_system(
                f"已连接到 {self.client.base_url}\n"
                "输入问题开始对话，或输入 /help 查看命令。\n"
            )
```

- [ ] **Step 3: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add pyproject.toml src/deepsearch/tui/app.py
git commit -m "Phase 6 Task 3: PDF 可选依赖 + 欢迎信息更新"
```

---

## Task 4: 端到端验证

- [ ] **Step 1: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: ALL PASS

- [ ] **Step 2: Verify command parsing works**

```bash
cd /home/ivan/Projects/deepsearch-tui && uv run python -c "
from deepsearch.tui.commands import parse_command, COMMANDS

# 验证命令解析
assert parse_command('/help')[0] == 'help'
assert parse_command('/index ./docs api')[0] == 'index'
assert parse_command('/collections')[0] == 'collections'
assert parse_command('/delete old')[0] == 'delete'
assert parse_command('你好') is None
assert parse_command('/unknown') is None

print('✅ 命令解析验证通过')
print(f'可用命令: {list(COMMANDS.keys())}')
"
```
Expected: 命令解析正确

- [ ] **Step 3: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add -A
git commit -m "Phase 6 完成: 多知识库管理 — TUI 斜杠命令"
```

---

## 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] `/help` 显示命令列表
- [ ] `/index <path> <collection>` 索引文件到知识库
- [ ] `/collections` 列出所有知识库
- [ ] `/delete <collection>` 删除知识库
- [ ] 普通消息（非 `/` 开头）正常发送给 agent
- [ ] pyproject.toml 有 `pdf` optional dependency
