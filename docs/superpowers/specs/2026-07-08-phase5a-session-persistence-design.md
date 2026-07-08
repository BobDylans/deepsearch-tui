# Phase 5A: 会话持久化 + 断线重连设计

> 日期：2026-07-08 | 状态：已批准

## 1. 目标

TUI 重启后恢复上次对话，用户不会丢失会话上下文。thread_id 持久化到本地文件，启动时自动拉取历史消息渲染回 ChatLog。

## 2. 架构

```
TUI 启动 (on_mount)
  │
  ├── SessionStore.load() → 读取 sessions.json
  │     → active_thread_id + 会话列表
  │
  ├── 有活跃 thread_id?
  │     ├── YES → client.restore_session(thread_id)
  │     │        → GET /threads/{id}/state
  │     │        → 从 state.values.messages 渲染历史到 ChatLog
  │     └── NO  → 显示欢迎信息，等待输入
  │
  ├── 用户发消息 → ensure_thread() → SessionStore.set_active + save
  │
  └── Ctrl+N 新建 → client 新 thread → SessionStore.add_session + save
```

## 3. 组件

### 3.1 SessionStore

存储路径：`~/.local/share/deepsearch-tui/sessions.json`

```json
{
    "active_thread_id": "abc-123",
    "sessions": [
        {"thread_id": "abc-123", "title": "关于TUI架构的对话", "created_at": "2026-07-08T12:00:00Z", "last_active": "2026-07-08T12:30:00Z"},
        {"thread_id": "def-456", "title": "数据库优化", "created_at": "2026-07-08T11:00:00Z", "last_active": "2026-07-08T11:45:00Z"}
    ]
}
```

方法：
- `load() -> SessionStore` — 读取 JSON，不存在则空 store
- `save() -> None` — 写入 JSON（原子写：先写 tmp 再 rename）
- `add_session(thread_id, title="") -> None` — 追加新会话
- `set_active(thread_id) -> None` — 设置活跃会话
- `update_last_active(thread_id) -> None` — 更新最后活跃时间
- `list_sessions() -> list[dict]` — 按最后活跃降序
- `get_active() -> str | None` — 返回活跃 thread_id
- `generate_title(first_message: str) -> str` — 从首条消息截取前 20 字符作为标题

### 3.2 DeepSearchClient 扩展

新增 `restore_session(thread_id) -> list[dict]`：
- 调 `GET /threads/{thread_id}/state`
- 从 `response["values"]["messages"]` 提取消息列表
- 每条消息返回 `{"role": "user"|"ai", "content": str, "tool_calls": list}`
- fail-open：404 或任何错误返回空列表

### 3.3 EventBridge values 事件消费

当前 `_handle_values()` 只打日志。改为：
- 从 values 事件提取 `messages` 列表
- 如果 ChatLog 当前行数 < messages 数量，说明有遗漏消息（断线期间产出）
- 渲染缺失的消息到 ChatLog
- 限制：只在 `is_streaming=False` 时做对齐（避免和流式渲染冲突）

### 3.4 DeepSearchApp 扩展

- `on_mount()` — 启动时调 `SessionStore.load()` + `client.restore_session()` + 渲染历史
- `action_new_session()` — 新建会话后更新 SessionStore
- `_send_message()` — 发消息后更新 SessionStore（首次发消息时 add_session）
- 新增 `action_switch_session()` — Ctrl+S 打开会话列表选择

### 3.5 会话标题生成

首条用户消息的前 20 个字符作为标题。不调 LLM 生成标题（YAGNI，避免额外 API 调用）。

## 4. 实现顺序

1. SessionStore（本地文件读写，无外部依赖）
2. DeepSearchClient.restore_session()（HTTP 查询）
3. EventBridge values 事件消费（状态对齐）
4. DeepSearchApp 启动恢复 + 会话切换
5. 端到端验证

## 5. 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] TUI 启动时自动恢复上次会话的历史消息
- [ ] Ctrl+N 新建会话后，sessions.json 更新
- [ ] 重启 TUI 后能看到之前的对话
- [ ] Ctrl+S 可以切换到其他历史会话
- [ ] values 事件被正确消费（不再只打日志）

## 6. 不做的事（YAGNI）

- ❌ LLM 生成会话标题（用首条消息截取）
- ❌ 会话搜索/过滤（列表足够用）
- ❌ 会话删除（后续再加）
- ❌ 断线自动重连（当前 on_disconnect=cancel，手动恢复足够）
- ❌ 跨设备同步（本地文件足够）
- ❌ 加密存储（thread_id 不是敏感信息）
