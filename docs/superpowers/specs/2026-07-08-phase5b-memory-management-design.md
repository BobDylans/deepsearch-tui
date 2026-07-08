# Phase 5B: 记忆管理 — 滑动窗口 + 摘要压缩设计

> 日期：2026-07-08 | 状态：待批准

## 1. 目标

让 agent 有跨轮记忆能力。对话超过窗口阈值时，旧消息被 LLM 摘要压缩成文本，注入到 `conversation_memory_text` → `dynamic_prompt` → system prompt。近期消息继续走 LangGraph `messages` reducer（完整保留）。

## 2. 架构

```
Graph 拓扑: START → context_loader → main → END

context_loader 节点:
  1. 从 state.messages 读取对话历史
  2. messages <= WINDOW_SIZE? → 全量格式化为文本
  3. messages > WINDOW_SIZE?
     → 最近 WINDOW_SIZE 条：格式化为"近期对话"
     → 更早的消息：LLM 摘要压缩为"历史摘要"
  4. 写入 state.conversation_memory_text
  5. 同时加载 collections_metadata（可用知识库列表）

main 节点 (不变):
  - dynamic_prompt 从 state 读取 conversation_memory_text
  - 注入到 system prompt 的 "## 对话历史" 段落
```

## 3. 滑动窗口策略

```
消息列表: [msg1, msg2, ..., msg20]  (20条)

WINDOW_SIZE = 10 (最近10条直接保留)
SUMMARY_THRESHOLD = 12 (超过12条才触发摘要)

if len(messages) <= SUMMARY_THRESHOLD:
    # 全量保留，不做摘要
    memory_text = format_all_messages(messages)
else:
    # 拆分
    old_messages = messages[:-WINDOW_SIZE]   # [msg1..msg10] → 摘要
    recent_messages = messages[-WINDOW_SIZE:] # [msg11..msg20] → 直接格式化

    # 旧消息摘要（缓存，只在 old_messages 变化时重新生成）
    summary = await summarize_messages(old_messages)

    memory_text = f"## 历史摘要\n{summary}\n\n## 近期对话\n{format(recent_messages)}"
```

**摘要缓存**：摘要结果缓存在 thread state 的 `conversation_summary` 字段中。下一轮如果旧消息集没变（只是新增了近期消息），直接复用缓存。只有当旧消息集变化（即窗口滑动）时才重新摘要。

## 4. 组件

### 4.1 新建文件

| 文件 | 职责 |
|------|------|
| `src/deepsearch/graphs/main/nodes/__init__.py` | nodes 包初始化 |
| `src/deepsearch/graphs/main/nodes/context_loader.py` | context_loader 节点：记忆加载 + 知识库元数据 |
| `src/deepsearch/services/memory/summarizer.py` | 滑动窗口 + LLM 摘要服务 |
| `tests/test_context_loader.py` | context_loader 节点测试 |
| `tests/test_summarizer.py` | 摘要服务测试 |

### 4.2 修改文件

| 文件 | 改动 |
|------|------|
| `src/deepsearch/utils/state.py` | 加 `conversation_summary: str` 字段（摘要缓存） |
| `src/deepsearch/config/settings.py` | 加 `MemorySettings`（window_size, summary_threshold） |
| `src/deepsearch/graphs/main/graph.py` | 拓扑改为 START → context_loader → main → END |

### 4.3 MemorySettings 配置

```python
class MemorySettings(BaseSettings):
    """对话记忆管理配置。"""
    model_config = SettingsConfigDict(extra="ignore")
    window_size: int = 10          # 最近 N 条消息直接保留
    summary_threshold: int = 12    # 超过 N 条才触发摘要
    summary_max_tokens: int = 500  # 摘要最大 token 数
```

环境变量：`AGENT_MEMORY__WINDOW_SIZE=10`, `AGENT_MEMORY__SUMMARY_THRESHOLD=12`

### 4.4 Summarizer 服务

```python
class ConversationSummarizer:
    """滑动窗口 + LLM 摘要压缩。"""

    def __init__(self, settings: AppSettings):
        self._settings = settings
        self._model = None  # 延迟创建 tagging model

    async def build_memory_text(
        self,
        messages: list,
        cached_summary: str = "",
    ) -> tuple[str, str]:
        """构建对话记忆文本。

        Returns:
            (memory_text, new_summary)
            - memory_text: 注入 prompt 的对话历史文本
            - new_summary: 更新后的摘要缓存（未变化时等于 cached_summary）
        """
```

**摘要 prompt**（简洁，一次普通生成）：
```
请将以下对话历史压缩为简洁的摘要，保留关键信息（用户意图、已确定的事实、重要决策）。

对话历史:
{old_messages_text}

摘要（不超过 500 字）:
```

### 4.5 context_loader 节点

```python
async def context_loader_node(state, config=None) -> dict:
    """预取对话记忆 + 知识库元数据。"""
    messages = state.get("messages", [])
    cached_summary = state.get("conversation_summary", "")

    # 1. 构建记忆文本
    summarizer = get_summarizer()
    memory_text, new_summary = await summarizer.build_memory_text(messages, cached_summary)

    # 2. 加载知识库列表
    from deepsearch.services.rag.retriever import RetrievalService
    service = RetrievalService()
    collections = await asyncio.to_thread(service.list_collections)

    return {
        "conversation_memory_text": memory_text,
        "conversation_summary": new_summary,
        "collections_metadata": collections,
    }
```

## 5. 实现顺序

1. MemorySettings 配置 + state 字段
2. Summarizer 服务（滑动窗口 + LLM 摘要 + 缓存）
3. context_loader 节点
4. graph 拓扑扩展
5. 端到端验证

## 6. 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] 短对话（< 12 条消息）：全量保留，不调 LLM 摘要
- [ ] 长对话（> 12 条消息）：旧消息被摘要，近期消息直接保留
- [ ] 摘要缓存：连续两轮不触发重新摘要（窗口未滑动）
- [ ] `conversation_memory_text` 被注入到 system prompt
- [ ] `collections_metadata` 被注入到 system prompt

## 7. 不做的事（YAGNI）

- ❌ 后台 memory worker（family-agent 的 enqueue_memory_job 模式，过于复杂）
- ❌ Redis 持久化长期记忆（本地 ChromaDB + LangGraph checkpointer 足够）
- ❌ MEMORY.md 整文档重写（family-agent 模式，YAGNI）
- ❌ 用户画像/长期偏好（Phase 6+ 再考虑）
- ❌ 摘要质量校验（family-agent 的 _validate_memory_document，YAGNI）
