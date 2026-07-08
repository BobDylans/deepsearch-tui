# Phase 3: Middleware + Thinking 改造设计

> 日期：2026-07-08 | 状态：待批准

## 1. 目标

让 TUI 的思维轨迹面板和检索来源面板有数据。通过 middleware 链在 agent 执行过程中发送 custom 事件，TUI 端消费并渲染。

**核心约束**：复用 family-agent 的事件协议（envelope 格式），改 TUI 端适配，保持两个项目协议一致。

## 2. 架构

```
                          LangGraph API Server
                                 │
                    ┌────────────┴────────────┐
                    │   create_agent middleware 链   │
                    │   ┌──────────────────┐   │
                    │   │ dynamic_prompt   │   │  ← system prompt 注入
                    │   │ AnalyticsMW      │   │  ← telemetry: model/tool 计时
                    │   │ OutputLoggingMW  │   │  ← structlog 日志
                    │   │ ThinkingMW       │   │  ← thinking custom 事件
                    │   └──────────────────┘   │
                    │           │              │
                    │    custom SSE events      │
                    │    (thinking, telemetry)  │
                    └────────────┬────────────┘
                                 │
                          SSE stream
                                 │
                    ┌────────────┴────────────┐
                    │     TUI EventBridge       │
                    │   (适配 family-agent 格式)  │
                    │   ┌──────────────────┐   │
                    │   │ ThinkingPanel    │   │  ← 解析 thinking.phase_started 等
                    │   │ SourcePanel      │   │  ← 解析 retrieval_result
                    │   │ ChatLog          │   │  ← messages/partial + tool 摘要
                    │   └──────────────────┘   │
                    └─────────────────────────┘
```

## 3. 事件协议

### 3.1 Thinking 事件（复用 family-agent envelope）

所有 thinking 事件使用共享 envelope 骨架：

```python
{
    "type": "thinking",
    "schema_version": "thinking_event/v1",
    "event_name": "thinking.phase_started",  # 或 entry_added / chunk / completed
    "emitted_at": "2026-07-08T12:00:00.000Z",
    "tags": ["deepsearch_main"],
    "context": {"thread_id": "...", "run_id": "..."},
    "subject": {"agent_name": "deepsearch_main", "agent_role": "main", "domain": "deepsearch"},
    "business": {"scene": "deepsearch"},
    "payload": { ... },  # 各事件类型不同
}
```

**4 种事件 + deepsearch 阶段映射：**

| 事件 | 触发时机 | payload 关键字段 |
|------|---------|-----------------|
| `thinking.phase_started` | 阶段切换时 | `phase_id`, `status="active"`, `default_title`(首个) |
| `thinking.entry_added` | 工具调用前后 | `card_id`, `phase_id`, `entry: {entry_id, kind, text}` |
| `thinking.chunk` | 模型 reasoning 增量 | `phase_id`, `text`, `source="model_stream"` |
| `thinking.completed` | 本轮收口 | `phase_id`, `status="completed"`, `run_status` |

### 3.2 deepsearch 阶段枚举

替代 family-agent 的 INTENT/NEED_SPECIALIST/SUPPLY_SPECIALIST/RESULT：

```python
class ThinkingPhaseId(StrEnum):
    UNDERSTANDING_QUERY = "understanding_query"   # 理解用户查询
    RETRIEVING = "retrieving"                     # 检索文档
    ANALYZING = "analyzing"                       # 分析检索结果
    SYNTHESIZING = "synthesizing"                 # 综合多来源
    RESPONDING = "responding"                     # 生成最终回复
```

**阶段推进逻辑：**
- `abefore_agent` → 激活 `UNDERSTANDING_QUERY`
- `awrap_tool_call` before → 根据工具名推进到 `RETRIEVING`（vector_search/fulltext_search/read_document）
- `awrap_tool_call` after → 推进到 `ANALYZING`
- `awrap_model_call` after（无 tool_calls，有 content）→ 推进到 `SYNTHESIZING` / `RESPONDING`
- `aafter_agent` → `RESPONDING` + `thinking.completed`

### 3.3 Retrieval Result 事件（新增）

在 `awrap_tool_call` 的 after 阶段，对检索类工具（vector_search/fulltext_search）发送检索结果到 SourcePanel：

```python
{
    "type": "custom",
    "name": "retrieval_result",
    "data": {
        "query": "原始查询",
        "tool": "vector_search",
        "results": [
            {"source": "...", "score": 0.89, "content": "...", "collection": "..."}
        ],
        "total": 5
    }
}
```

**实现方式**：在 ThinkingMiddleware 的 `awrap_tool_call` after hook 中，解析工具返回的文本（已格式化为 `[1] (score: 0.89) 来源: ...`），提取结构化数据发送。或者更简洁的方式——让检索工具直接在返回前通过 `get_stream_writer()` 发送 custom 事件。

选择后者更简洁：**在 `search_tools.py` 的 `vector_search` 和 `fulltext_search` 工具中直接发送 `retrieval_result` custom 事件**。ThinkingMiddleware 只负责 thinking 事件。

## 4. 组件设计

### 4.1 复用的基础设施（直接复制，改包名）

| 文件 | 来源 | 改动 |
|------|------|------|
| `utils/custom_event_envelope.py` | family-agent | 改包名，无逻辑改动 |
| `runtime/root_stream_writer.py` | family-agent | 改包名 |
| `utils/runtime_ids.py` | family-agent | 改包名 |
| `middleware/event_identity.py` | family-agent | 简化 AgentRole（只保留 MAIN），去掉 need/supply spec |

### 4.2 精简版 middleware

| 文件 | 改造点 |
|------|--------|
| `middleware/analytics.py` | 保留 model/tool/agent 三类 telemetry 事件，去掉 need/supply 字段，简化 `_summarize_tool_result` |
| `middleware/output_logging.py` | 几乎直接复制，去掉 `build_subagent_bridge_output_fields` |
| `middleware/thinking_trace/thinking_contract.py` | 阶段枚举改为 deepsearch 5 阶段 |
| `middleware/thinking_trace/thinking_events.py` | 直接复制（依赖 envelope + identity） |
| `middleware/thinking_trace/thinking.py` | **改造量最大**：去掉 child/parent handoff、delegate tool 跳过、need/supply 阶段映射。保留：abefore_agent(激活 UNDERSTANDING_QUERY)、awrap_model_call(reasoning + 阶段推进)、awrap_tool_call(fact entry + retrieval 事件)、aafter_agent(收口)。目标 < 400 行 |

### 4.3 Graph 拓扑扩展

从 `START → main → END` 扩展为：

```
START → graph_entry → context_loader → main → graph_exit → END
```

| 节点 | 职责 |
|------|------|
| `graph_entry` | 清空上一轮遗留字段，可发入口 telemetry（可选） |
| `context_loader` | 预取 `rag_context_text` / `collections_metadata` / `conversation_memory_text`，填充到 state 供 dynamic_prompt 使用 |
| `main` | 现有 agent.ainvoke(subgraphs=True) |
| `graph_exit` | 清理，可发出口 telemetry（可选） |

**context_loader 设计**：
- 简单实现：从用户最后一条消息提取查询，调用 RetrievalService 预检索，结果写入 `rag_context_text`
- 同时加载 `collections_metadata`（可用知识库列表）
- `conversation_memory_text` 暂时为空（Phase 5 再做）

### 4.4 TUI 端改造

| 文件 | 改造点 |
|------|--------|
| `tui/event_bridge.py` | `_handle_custom` 改为解析 family-agent envelope 格式：`type=thinking` → 按 `event_name` 路由 phase_started/entry_added/chunk/completed |
| `tui/widgets/thinking_panel.py` | `update_trace` 改为接收 thinking envelope 事件流，内部维护完整 trace 状态（增量合并 phase/entry/chunk），重新渲染 |

**ThinkingPanel 新协议适配**：
- 收到 `phase_started` → 更新 `current_phase_id` + 添加/激活 step
- 收到 `entry_added` → 向对应 phase 的 entries 追加 fact entry
- 收到 `chunk` → 向对应 phase 的 reasoning entries 追加文本
- 收到 `completed` → 标记整体完成

## 5. 实现顺序

1. **基础设施复制**：custom_event_envelope / root_stream_writer / runtime_ids / event_identity（改包名）
2. **thinking_contract**：定义 deepsearch 阶段枚举
3. **thinking_events**：复制 emit_thinking_event helper
4. **检索工具发送 retrieval_result**：在 vector_search/fulltext_search 中加 `get_stream_writer()` 调用
5. **ThinkingMiddleware**：精简版，~300-400 行
6. **AnalyticsMiddleware + OutputLoggingMiddleware**：精简版
7. **agent.py**：middleware 链接入 create_agent
8. **graph 拓扑扩展**：graph_entry → context_loader → main → graph_exit
9. **TUI event_bridge + ThinkingPanel**：适配 family-agent envelope 格式
10. **端到端测试**：启动 server + TUI，验证思维轨迹和检索来源面板有数据

## 6. 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] API server 启动成功，`/ok` 返回正常
- [ ] 发送检索类问题，TUI 思维轨迹面板显示 5 个阶段推进
- [ ] TUI 检索来源面板显示检索结果表格
- [ ] TUI 调试面板显示 analytics 事件
- [ ] `thinking.phase_started` / `entry_added` / `completed` 事件正确发送
- [ ] `retrieval_result` 事件正确发送

## 7. 不做的事（YAGNI）

- ❌ child/parent handoff（单 agent 不需要）
- ❌ need/supply 业务阶段
- ❌ `enqueue_memory_job` 节点（Phase 5 再做）
- ❌ FamilyRunContext / timing 装饰器（telemetry 用 middleware 内的计时足够）
- ❌ durable thinking UI 卡片（`push_ui_message`），只用 custom stream 事件
- ❌ `thinking_reasoning_handoff` state 字段
