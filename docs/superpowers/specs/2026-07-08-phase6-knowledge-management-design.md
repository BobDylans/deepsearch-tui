# Phase 6: 多知识库管理设计

> 日期：2026-07-08 | 状态：待批准

## 1. 目标

用户可以在 TUI 内管理知识库：索引文档、查看知识库列表、删除知识库。检索工具支持按 collection 过滤。

## 2. 现状分析

Phase 6 的大部分基础设施已存在：
- ✅ `DocumentIndexer` 支持 15+ 种文件格式、PDF、代码分块、防重复索引
- ✅ `RAGClient` 支持多 collection 管理（create/list/delete）
- ✅ `cli/index.py` 有完整 CLI（index/list/delete）
- ✅ `RAGClient.search()` 支持 `where` metadata filtering
- ❌ TUI 内无知识库管理命令
- ❌ 检索工具 `vector_search` 未暴露 collection 过滤给 agent（其实已有 `collection` 参数）
- ❌ PDF 支持 PyPDFLoader 是可选依赖，未在 pyproject.toml 声明

## 3. 设计

### 3.1 TUI 斜杠命令

在 `on_chat_input_submitted` 中拦截以 `/` 开头的输入，路由到命令处理器：

| 命令 | 功能 |
|------|------|
| `/index <path> <collection>` | 索引文件/目录到知识库 |
| `/collections` | 列出所有知识库 |
| `/delete <collection>` | 删除知识库 |
| `/help` | 显示可用命令 |

命令在后台异步执行（索引可能耗时），结果渲染到 ChatLog。

### 3.2 实现

新建 `src/deepsearch/tui/commands.py` — 斜杠命令处理器：
- `handle_command(text: str, app: DeepSearchApp) -> bool` — 返回 True 表示是命令已处理
- 每个命令一个 async 方法
- 索引用 `asyncio.to_thread` 包装同步 indexer
- 结果通过 `app.query_one(ChatLog).render_system()` 渲染

修改 `src/deepsearch/tui/app.py` — `on_chat_input_submitted` 中加斜杠命令拦截。

### 3.3 PDF 支持

在 `pyproject.toml` 的 `[project.optional-dependencies]` 加 `pdf = ["pypdf>=4.0"]`。

## 4. 不做的事（YAGNI）

- ❌ 不在 TUI 内做文件浏览器（用户输入路径）
- ❌ 不做 collection 重命名（删除+重建即可）
- ❌ 不做 metadata filtering 的 TUI UI（agent 自己决定）
- ❌ 不做批量索引进度条（notify 足够）
