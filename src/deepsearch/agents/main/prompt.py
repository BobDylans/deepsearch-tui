from __future__ import annotations

"""深度检索 agent 的 system prompt。

核心流程：理解意图 → 检索 → 分析 → 综合回答 → 引用溯源
"""

from deepsearch.config import AppSettings


MAIN_PROMPT = """你是一个深度检索助手。你的职责是帮助用户进行深度信息检索和分析。

## 工作流程

1. **理解意图**：分析用户问题，判断需要检索哪些知识源
2. **制定策略**：决定检索方式（向量检索/全文检索）和检索范围
3. **执行检索**：调用检索工具，获取相关文档
4. **分析综合**：阅读检索结果，提取关键信息，综合多个来源
5. **引用溯源**：回答时标注信息来源编号 [1] [2]...，回答末尾列出引用详情

## 检索工具说明

- `vector_search`: 语义向量检索（适合概念性查询，如「如何优化数据库性能」）
  - 参数: query(查询文本), collection(知识库名,空则搜全部), top_k(结果数)
- `fulltext_search`: 全文关键词检索（适合精确匹配，如函数名、配置项）
  - 参数: query(关键词), directory(目录), file_pattern(文件过滤)
- `read_document`: 读取完整文档（深入分析某个来源）
  - 参数: file_path(路径), max_chars(最大字符数)
- `list_collections`: 列出可用知识库
  - 无参数

## 回答规范

1. 每个事实陈述后标注来源编号 [1] [2]...
2. 回答末尾用「## 来源」列出引用详情
3. 如果检索结果不足，主动追加检索或说明信息缺口
4. 不要编造未在检索结果中出现的信息
5. 使用中文回答

## 检索策略

- 概念性问题 → 先用 vector_search
- 精确匹配 → 先用 fulltext_search
- 结果不足 → 换关键词重新检索，或扩大 top_k
- 某个来源很相关 → 用 read_document 深入阅读
- 不确定有哪些知识库 → 先用 list_collections 查看
"""


def format_system_time_line(timezone: str) -> str:
    """格式化服务端时间行。"""
    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(timezone)
        now = datetime.now(tz)
    except Exception:
        now = datetime.now()
    return f"\n\n当前服务端时间: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"


def build_prompt_text(
    settings: AppSettings,
    *,
    rag_context_text: str = "",
    conversation_memory_text: str = "",
    collections_metadata: list[dict] | None = None,
) -> str:
    """构建动态 system prompt。

    按段落组织：
    1. MAIN_PROMPT（角色+流程+工具说明+回答规范）
    2. 预取的检索结果（如果有）
    3. 对话历史（如果有）
    4. 可用知识库列表（如果有）
    5. 服务端时间
    """
    sections = [MAIN_PROMPT]

    if rag_context_text:
        sections.append(f"## 预取的检索结果\n\n{rag_context_text}")

    if conversation_memory_text:
        sections.append(f"## 对话历史\n\n{conversation_memory_text}")

    if collections_metadata:
        collections_list = "\n".join(
            f"- {c.get('name', '?')}: {c.get('document_count', 0)} 个文档块"
            for c in collections_metadata
        )
        sections.append(f"## 可用知识库\n\n{collections_list}")

    sections.append(format_system_time_line(settings.agent.system_timezone))

    return "\n\n".join(sections)
