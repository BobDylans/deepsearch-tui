# DeepSearch TUI — 开发交接文档

> 本文档供接手的 agent 阅读，包含项目现状、已完成的工作、待完成的工作、已知问题和启动指南。
>
> 最后更新：2026-07-08 | 提交：518b3d3

---

## 1. 项目概述

**DeepSearch TUI** 是一个终端原生的对话式深度检索 agent，仿照 family-agent 架构构建。

- **项目路径**: `/home/ivan/Projects/deepsearch-tui`
- **GitHub 账号**: `BobDylans`（仓库尚未创建）
- **完整方案文档**: `/home/ivan/Projects/family-agent/docs/deepsearch-tui/PLAN.md`
- **技术栈**: LangGraph + LangChain `create_agent` + ChromaDB + Textual TUI

### 架构

```
Textual TUI  ──SSE──>  LangGraph API Server  ──>  Graph (create_agent + 检索工具)
```

---

## 2. 当前状态

### 已完成

| Phase | 状态 | 说明 |
|-------|------|------|
| **Phase 1** | ✅ 已提交 | 项目骨架 + 配置层 + CLI launcher + 占位 graph |
| **Phase 2** | ✅ 已提交 | 检索引擎(ChromaDB) + 4个检索工具 + agent 构建 + 真实 graph |
| **Phase 4** | ⚠️ 部分完成 | TUI 前端代码已写但未经测试验证（app/client/widgets/tests） |
| **Phase 3** | ❌ 未开始 | Middleware + Thinking 改造 |
| **Phase 5** | ❌ 未开始 | 会话持久化 + 记忆管理 |
| **Phase 6** | ❌ 未开始 | 文档索引完善 + 多知识库管理 |
| **Phase 7** | ❌ 未开始 | 推送到 GitHub |

### 已验证通过

- ✅ `load_settings()` 正常加载配置
- ✅ Agent 构建成功（4 个工具：vector_search / fulltext_search / read_document / list_collections）
- ✅ Graph 构建成功（nodes: `__start__`, `main`, `__end__`）
- ✅ API server 启动成功，`/ok` 返回 `{"ok":true}`

---

## 3. 项目结构

```
deepsearch-tui/
├── pyproject.toml              # 包定义 + 依赖 + CLI 入口
├── langgraph.json             # graph 注册（路径: ./src/deepsearch/graphs/main/entry.py:graph）
├── .env.base                  # LLM 凭证 + 基础配置
├── .env.inmem                 # 内存运行时 overlay
├── .env                       # 运行态产物（.env.base + .env.inmem 合并，git ignore）
├── .gitignore
├── README.md
├── src/
│   └── deepsearch/
│       ├── __init__.py
│       ├── types.py           # AgentType 别名
│       ├── config/            # 配置体系（复用 family-agent 模式）
│       │   ├── settings.py    # AppSettings（精简版，含 RagSettings）
│       │   └── env_runtime.py # .env 合并机制
│       ├── llm/               # LLM 工厂（完全复用 family-agent）
│       │   ├── factory.py     # create_main_model / create_chat_model
│       │   └── reasoning_model.py  # ReasoningChatOpenAI
│       ├── cli/               # CLI 入口
│       │   ├── lang_dev.py    # LangGraph dev server 启动器
│       │   ├── lang_common.py # 共享 launcher 逻辑
│       │   ├── tui.py         # TUI 启动入口（占位）
│       │   └── index.py       # 文档索引 CLI
│       ├── dev/               # 开发工具
│       │   └── langgraph_logging_patch.py  # 精简版 structlog 日志 patch
│       ├── config/            # 配置
│       ├── agents/            # Agent 构建
│       │   ├── agent_specs.py # MainAgentSpec
│       │   └── main/
│       │       ├── agent.py   # build_conversation_agent（create_agent + @dynamic_prompt）
│       │       ├── prompt.py  # 深度检索 system prompt
│       │       └── tools.py   # 工具装配
│       ├── graphs/            # 图编排
│       │   └── main/
│       │       ├── graph.py   # 主图（START→main→END）
│       │       └── entry.py   # 模块级 graph 单例
│       ├── services/          # 外部服务
│       │   ├── rag/           # RAG 服务
│       │   │   ├── client.py     # ChromaDB 封装（多 collection + metadata filtering）
│       │   │   ├── indexer.py    # 文档索引服务
│       │   │   └── retriever.py  # 高层检索接口
│       │   └── embedding/     # Embedding 服务
│       │       └── factory.py    # Embedding 模型工厂
│       ├── tools/             # 检索工具链
│       │   ├── search_tools.py    # 4 个 @tool: vector_search/fulltext_search/read_document/list_collections
│       │   ├── rag_tools.py       # 工具导出
│       │   └── tool_registry.py   # 中文显示名映射
│       ├── tui/               # Textual TUI 前端（Phase 4，已写未验证）
│       │   ├── app.py         # Textual App 主类
│       │   ├── client.py      # LangGraph SSE client
│       │   ├── event_bridge.py # SSE 事件→UI 渲染桥接
│       │   ├── theme.tcss     # Textual CSS 主题
│       │   └── widgets/       # 自定义 Widget
│       │       ├── chat_log.py
│       │       ├── input_area.py
│       │       ├── source_panel.py
│       │       └── thinking_panel.py
│       └── utils/
│           └── state.py       # DeepSearchState（含检索字段）
├── tests/
│   ├── test_event_bridge.py   # TUI 事件桥接测试
│   └── test_tui_client.py     # TUI SSE client 测试
└── data/                      # 本地数据（git ignore）
    └── chromadb/              # ChromaDB 持久化
```

---

## 4. 关键配置

### 环境变量

```bash
# .env.base 中的关键配置
AGENT_MODEL__MODEL=qwen3.7-plus-fast
AGENT_MODEL__BASE_URL=https://fastai.enncloud.cn/v1
AGENT_MODEL__API_KEY=sk-jwAzQIoT-2LD6cub6-mVdT0HIN-RuWicS7L
AGENT_BACKEND__TYPE=filesystem
AGENT_BACKEND__FILESYSTEM_ROOT=./data

# .env.inmem 中的关键配置
LANGGRAPH_RUNTIME_EDITION=inmem
AGENT_RAG__PERSIST_DIR=./data/chromadb
AGENT_RAG__DEFAULT_TOP_K=5
```

### 启动命令

```bash
# 所有命令都必须在 deepsearch-tui 目录下执行
cd /home/ivan/Projects/deepsearch-tui

# 1. 安装依赖
uv sync --extra dev

# 2. 安装 langgraph-cli[inmem]（uv sync 可能移除它，需要手动补装）
uv pip install --python .venv/bin/python "langgraph-cli[inmem]"

# 3. 重新安装 editable 包
uv pip install --python .venv/bin/python -e .

# 4. 重新生成 .env（如果 .env 不存在或过期）
RUN_ENV=inmem uv run python -c "from deepsearch.config.env_runtime import prepare_runtime_env_for_current_repo; prepare_runtime_env_for_current_repo()"

# 5. 启动 API server
uv run python src/deepsearch/cli/lang_dev.py dev --port 8124 --no-browser

# 6. 索引文档
uv run python -m deepsearch.cli.index <path> <collection_name>
uv run python -m deepsearch.cli.index --list

# 7. 运行测试
uv run pytest -q
```

---

## 5. 已知问题和注意事项

### 5.1 ⚠️ uv sync 会移除 langgraph-cli[inmem]

`pyproject.toml` 里的依赖 `langgraph-cli>=0.4.30` 不包含 `[inmem]` extra。
每次 `uv sync` 后需要手动补装：

```bash
uv pip install --python .venv/bin/python "langgraph-cli[inmem]"
```

**建议修复**：在 `pyproject.toml` 里把 `langgraph-cli` 改为 `langgraph-cli[inmem]>=0.4.30`。

### 5.2 ⚠️ 工作目录问题

bash 工具的工作目录默认是 `/home/ivan/Projects/family-agent`。
**所有 deepsearch-tui 的命令必须在命令前加 `cd /home/ivan/Projects/deepsearch-tui &&`**，
否则会读到 family-agent 的 `.env` 导致配置冲突。

### 5.3 ⚠️ Embedding 默认用 local（HuggingFace）

`fastai.enncloud.cn` 网关**不支持** OpenAI embedding API（返回 404）。
所以 `RagSettings.embedding_provider` 默认设为 `"local"`，使用 HuggingFace `all-MiniLM-L6-v2`。

**安装本地 embedding 依赖**：
```bash
uv pip install --python .venv/bin/python "sentence-transformers" "langchain-huggingface"
```

`sentence-transformers` 安装较慢（需要下载 PyTorch），可能需要 5-10 分钟。

### 5.4 ⚠️ Phase 4 TUI 代码未验证

`tui/` 目录下的代码是另一个 agent 写的，**未经测试验证**。
需要：
1. 检查 `tui/app.py` 的 Textual App 类是否正确
2. 检查 `tui/client.py` 的 SSE 消费逻辑
3. 检查 `tui/event_bridge.py` 的事件分发
4. 运行 `tests/test_tui_client.py` 和 `tests/test_event_bridge.py`
5. 实际启动 TUI 测试交互

### 5.5 langgraph.json 路径

`langgraph.json` 中 graph 路径是 `./src/deepsearch/graphs/main/entry.py:graph`（注意 `src/` 前缀）。
这是因为项目用 `src/` layout，源码在 `src/deepsearch/` 下。

### 5.6 LLM 模块可能丢失

`uv sync` 有时会把 `src/deepsearch/llm/` 目录删掉（原因不明）。
如果遇到 `ModuleNotFoundError: No module named 'deepsearch.llm'`，从 family-agent 重新复制：

```bash
cp /home/ivan/Projects/family-agent/familyagent/llm/reasoning_model.py src/deepsearch/llm/
cp /home/ivan/Projects/family-agent/familyagent/llm/factory.py src/deepsearch/llm/
cp /home/ivan/Projects/family-agent/familyagent/llm/__init__.py src/deepsearch/llm/
sed -i 's/from familyagent\./from deepsearch./g' src/deepsearch/llm/factory.py src/deepsearch/llm/reasoning_model.py
sed -i 's/import familyagent\./import deepsearch./g' src/deepsearch/llm/factory.py src/deepsearch/llm/reasoning_model.py
```

---

## 6. 待完成工作

### Phase 3: Middleware + Thinking 改造（1-2 天）

**目标**：完整的 middleware 链 + 检索思维轨迹

**任务**：
1. 从 family-agent 复用 `middleware/analytics.py` + `output_logging.py` + `event_identity.py`
2. 改造 `middleware/thinking/`：阶段枚举改为：
   - `UNDERSTANDING_QUERY` → `RETRIEVING` → `ANALYZING` → `SYNTHESIZING` → `RESPONDING`
3. 在 `agents/main/agent.py` 的 `create_agent` 调用中加入 middleware 链
4. 实现 `nodes/runtime/reset_turn_end.py` + `graph_exit.py`
5. 扩展 graph 拓扑：`START → graph_entry → context_loader → main → graph_exit → END`

**参考**：family-agent 的 `familyagent/middleware/` 目录

### Phase 4: Textual TUI 前端验证和修复（2-3 天）

**目标**：终端 TUI 可用，能对话 + 看到检索结果 + 思维轨迹

**任务**：
1. 验证并修复 `tui/app.py` 的 Textual App 类
2. 验证并修复 `tui/client.py` 的 SSE 消费逻辑
3. 验证并修复 `tui/event_bridge.py` 的事件分发
4. 验证并修复 `tui/widgets/` 下的自定义 Widget
5. 实际启动 TUI 测试完整交互流程
6. 更新 `cli/tui.py` 为真实 TUI 启动入口

**验证标准**：
- `uv run deepsearch-tui` 启动 TUI
- 输入问题，看到流式 AI 回复
- 侧边面板显示检索来源和思维轨迹
- Ctrl+C 可中断流式输出

### Phase 5: 会话持久化 + 记忆管理（1-2 天）

**目标**：跨会话对话恢复 + 滑动窗口记忆

**任务**：
1. 实现 `nodes/retrieval/load_memory.py`（对话记忆加载节点）
2. 实现滑动窗口 + 摘要压缩记忆管理
3. 实现 TUI 中的会话切换/恢复
4. 实现断线重连状态对齐（`GET /threads/{id}/state`）

### Phase 6: 文档索引完善 + 多知识库管理（1-2 天）

**目标**：用户可以索引文档、管理知识库

**任务**：
1. 完善文档索引服务（支持 PDF/Markdown/代码/纯文本）
2. 实现多 collection 管理（创建/删除/列表）
3. 实现 metadata filtering（按标签/来源过滤检索范围）
4. 实现 TUI 中的知识库管理命令（`/index`、`/collections`）

### Phase 7: 推送到 GitHub（0.5 天）

**任务**：
1. 创建 GitHub 仓库：`gh repo create BobDylans/deepsearch-tui --public`
2. 整理 README.md
3. 推送代码：`git remote add origin git@github.com:BobDylans/deepsearch-tui.git && git push -u origin main`

---

## 7. family-agent 参考路径

复用 family-agent 模块时，参考这些路径：

```
/home/ivan/Projects/family-agent/
├── familyagent/
│   ├── composition/factory.py     # SharedContext / AgentRuntime 模式
│   ├── middleware/                # Analytics / OutputLogging / Thinking
│   │   ├── analytics.py
│   │   ├── output_logging.py
│   │   ├── event_identity.py
│   │   └── thinking_trace/
│   ├── graphs/
│   │   ├── timing.py              # timed_node 装饰器
│   │   └── family/main/graph.py   # 完整 graph 拓扑参考
│   ├── nodes/
│   │   ├── runtime/
│   │   │   ├── reset_turn_end.py  # graph 入口节点
│   │   │   └── graph_exit.py      # graph 出口节点
│   │   └── jobs/
│   │       └── enqueue_memory_job.py  # 后台任务投递
│   ├── tools/
│   │   ├── backend_tools.py       # DeepAgents backend 文件工具
│   │   └── ui_tools.py            # UI 交互工具
│   └── backends/
│       ├── __init__.py            # create_backend
│       └── scoped.py             # ScopedBackend
└── docs/deepsearch-tui/PLAN.md    # 完整方案文档
```

---

## 8. 设计决策记录

| 决策 | 选择 | 理由 |
|------|------|------|
| TUI 框架 | Textual | 独立项目，需要多面板 CSS 布局 + 主题系统 |
| 后端对接 | HTTP/SSE client → LangGraph API server | 解耦，复用 family-agent 的 SSE 协议 |
| Agent 框架 | LangChain `create_agent` + `@dynamic_prompt` | 复用 family-agent 验证过的模式 |
| RAG 引擎 | ChromaDB | 多 collection + metadata filtering，本地持久化 |
| Embedding | 默认 local（HuggingFace all-MiniLM-L6-v2） | fastai 网关不支持 embedding API |
| 日志 | structlog | 复用 family-agent 的日志体系 |
| 配置 | Pydantic Settings + `.env.base/.env.<RUN_ENV>` | 复用 family-agent 的 env 合并机制 |
| stream_mode | `["values", "messages", "custom"]` | messages 实时回复、custom 思维轨迹、values 状态对齐 |
