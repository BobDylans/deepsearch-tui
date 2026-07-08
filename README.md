# DeepSearch TUI

> 深度检索对话终端应用 — 基于 LangGraph + Textual TUI

## 快速开始

### 1. 安装依赖

```bash
cd /home/ivan/Projects/deepsearch-tui
uv sync --extra dev
uv pip install -e .
```

### 2. 启动 LangGraph API server

```bash
# 在另一个终端
cd /home/ivan/Projects/deepsearch-tui
PYTHONPATH=src uv run python -m deepsearch.cli.lang_dev dev --port 8123 --no-browser
```

### 3. 启动 TUI

```bash
uv run deepsearch-tui
# 或指定 server 地址
uv run deepsearch-tui --url http://127.0.0.1:8124
```

## 快捷键

| 快捷键 | 功能 |
|--------|------|
| `Ctrl+Enter` | 发送消息 |
| `Ctrl+C` | 中断流式输出 / 退出 |
| `Ctrl+N` | 新建会话 |
| `Ctrl+T` | 切换主题 |
| `Ctrl+H` | 显示/隐藏侧栏 |

## 布局

```
┌──────────────────────────────────────────────┐
│ Header: DeepSearch                            │
├──────────────────────────┬───────────────────┤
│ 对话区                    │ 侧边面板 (Tab)     │
│ - 用户消息                │ - 思维轨迹         │
│ - AI 流式回复             │ - 检索来源         │
│ - 工具调用摘要            │ - 调试信息         │
├──────────────────────────┴───────────────────┤
│ Input: [多行输入框]  Ctrl+Enter 发送           │
├──────────────────────────────────────────────┤
│ Footer: 快捷键提示                            │
└──────────────────────────────────────────────┘
```

## 架构

```
Textual TUI  ──HTTP/SSE──>  LangGraph API Server  ──>  Deep Agent (create_agent)
   (前端)                      (后端)                    + RAG 检索工具链
```

TUI 前端通过 HTTP/SSE 与 LangGraph API server 交互，不直接嵌入 agent。
这种解耦模式允许 TUI 和后端独立开发/部署。

## 测试

```bash
PYTHONPATH=src uv run pytest tests/ -v
```

## 项目结构

```
src/deepsearch/tui/
├── app.py              # Textual App 主类
├── client.py           # LangGraph SSE client 封装
├── event_bridge.py     # SSE 事件 → UI 渲染分发
├── theme.tcss          # Textual CSS 主题 (One Dark)
└── widgets/
    ├── chat_log.py     # 对话区 (流式 AI 回复)
    ├── input_area.py   # 多行输入框 (Ctrl+Enter 发送)
    ├── thinking_panel.py # 思维轨迹面板
    └── source_panel.py   # 检索来源面板
```
