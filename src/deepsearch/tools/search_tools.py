from __future__ import annotations

"""检索工具链：LangChain @tool 装配。

这些工具会被 create_agent 装配到 agent 的 ReAct 循环中。

工具列表：
- vector_search: 语义向量检索
- fulltext_search: 全文关键词检索（ripgrep）
- read_document: 读取完整文档
- list_collections: 列出可用知识库
"""

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field
from structlog.stdlib import get_logger

logger = get_logger(__name__)


# ===== Pydantic 参数 Schema =====


class VectorSearchInput(BaseModel):
    """向量检索参数。"""

    query: str = Field(description="检索查询文本，用自然语言描述你想找的内容")
    collection: str = Field(
        default="",
        description="知识库名称。空串则搜索所有知识库。",
    )
    top_k: int = Field(
        default=5,
        description="返回结果数量，默认 5",
        ge=1,
        le=20,
    )


class FulltextSearchInput(BaseModel):
    """全文检索参数。"""

    query: str = Field(description="搜索关键词")
    directory: str = Field(
        default="./data",
        description="搜索目录，默认 ./data",
    )
    file_pattern: str = Field(
        default="",
        description="文件名 glob 过滤，如 '*.py'。空则搜索所有文件。",
    )


class ReadDocumentInput(BaseModel):
    """读取文档参数。"""

    file_path: str = Field(description="文件路径")
    max_chars: int = Field(
        default=2000,
        description="最大返回字符数，默认 2000",
        ge=100,
        le=10000,
    )


class ListCollectionsInput(BaseModel):
    """列出知识库参数（无参数）。"""

    pass


# ===== 工具实现 =====


def _get_retrieval_service():
    """延迟获取检索服务单例。"""
    from deepsearch.services.rag.retriever import RetrievalService

    return RetrievalService()


def _emit_retrieval_result(
    query: str,
    tool_name: str,
    results: list[dict[str, Any]],
) -> None:
    """发送 retrieval_result custom 事件到 SSE 流。

    TUI SourcePanel 消费此事件展示检索结果表格。
    fail-open：无 writer 时不抛错。
    """
    try:
        writer = get_stream_writer()
    except Exception:
        return

    if writer is None:
        return

    # 检查是否是 no-op writer
    if (
        getattr(writer, "__name__", "") == "_no_op_stream_writer"
        and getattr(writer, "__module__", "").startswith("langgraph.")
    ):
        return

    event = {
        "type": "custom",
        "name": "retrieval_result",
        "data": {
            "query": query,
            "tool": tool_name,
            "results": results,
            "total": len(results),
        },
    }
    try:
        writer(event)
    except Exception:
        pass  # fail-open


@tool(args_schema=VectorSearchInput)
async def vector_search(
    query: str,
    collection: str = "",
    top_k: int = 5,
) -> str:
    """语义向量检索。适合概念性查询，如「如何优化数据库性能」「Python 异步编程最佳实践」。

    在知识库中搜索与查询语义最相似的文档片段。支持跨知识库检索。

    返回格式：
    [1] (score: 0.89) 来源: document.md
    <文档内容>

    [2] (score: 0.85) 来源: code.py
    <文档内容>
    """
    service = _get_retrieval_service()

    collections = [collection] if collection else None
    results = await service.search(query, collections=collections, top_k=top_k)

    # 发送 retrieval_result custom 事件（TUI SourcePanel 消费）
    _emit_retrieval_result(query, "vector_search", results)

    if not results:
        return "未找到相关文档。可以尝试更换关键词或扩大 top_k。"

    return service.format_for_prompt(results)


@tool(args_schema=FulltextSearchInput)
async def fulltext_search(
    query: str,
    directory: str = "./data",
    file_pattern: str = "",
) -> str:
    """全文关键词检索。适合精确匹配，如函数名、配置项、错误信息。

    使用 ripgrep 在本地文件中搜索关键词。返回匹配的行及上下文。

    返回格式：
    file.py:42
    matching line content

    file.py:67
    matching line content
    """
    # 构建 ripgrep 命令
    rg_args = ["rg", "-i", "-n", "--max-columns", "200", "--max-count", "50"]
    if file_pattern:
        rg_args.extend(["-g", file_pattern])
    rg_args.extend([query, directory])

    try:
        # 用 run_in_executor 包装同步 subprocess
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: subprocess.run(
                rg_args,
                capture_output=True,
                text=True,
                timeout=10,
            ),
        )
    except FileNotFoundError:
        return "错误: ripgrep (rg) 未安装。请安装: pacman -S ripgrep"
    except subprocess.TimeoutExpired:
        return "错误: 搜索超时（10秒），请缩小搜索范围。"

    if result.returncode == 1:
        # rg 返回码 1 = 无匹配
        return f"未找到匹配 '{query}' 的内容。"
    if result.returncode != 0:
        return f"搜索出错: {result.stderr[:500]}"

    output = result.stdout.strip()
    if not output:
        return f"未找到匹配 '{query}' 的内容。"

    # 截断过长的输出
    if len(output) > 3000:
        output = output[:3000] + "\n\n... (结果已截断，共更多匹配)"

    # 发送 retrieval_result custom 事件
    _emit_retrieval_result(
        query,
        "fulltext_search",
        [{"source": "fulltext", "score": 0.0, "content": output[:500], "collection": directory}],
    )

    return output


@tool(args_schema=ReadDocumentInput)
async def read_document(
    file_path: str,
    max_chars: int = 2000,
) -> str:
    """读取完整文档内容。当检索结果不够详细时，用此工具深入阅读某个文件。

    读取指定路径的文件内容，支持文本文件和代码文件。
    """
    path = Path(file_path)
    if not path.exists():
        return f"错误: 文件不存在: {file_path}"
    if not path.is_file():
        return f"错误: 不是文件: {file_path}"
    if path.stat().st_size > 1024 * 1024:  # 1MB
        return f"错误: 文件过大（>1MB），请用 fulltext_search 搜索特定内容。"

    try:
        # 用 to_thread 包装同步文件 I/O，避免阻塞事件循环
        content = await asyncio.to_thread(
            lambda: path.read_text(encoding="utf-8", errors="ignore")
        )
    except Exception as e:
        return f"错误: 读取文件失败: {e}"

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n\n... (文件共 {len(content)} 字符，已截断到 {max_chars})"

    return content


@tool(args_schema=ListCollectionsInput)
async def list_collections() -> str:
    """列出所有可用的知识库（向量检索集合）。

    返回每个知识库的名称和文档数量。
    """
    service = _get_retrieval_service()
    # ChromaDB 的 list_collections 是同步 API，用 to_thread 避免阻塞事件循环
    collections = await asyncio.to_thread(service.list_collections)

    if not collections:
        return "当前没有知识库。使用 'deepsearch index <path> <collection>' 创建知识库。"

    lines = ["可用知识库:"]
    for c in collections:
        lines.append(f"  - {c['name']}: {c['document_count']} 个文档块")
    return "\n".join(lines)


# ===== 工具列表导出 =====


def get_search_tools() -> list:
    """获取所有检索工具。"""
    return [vector_search, fulltext_search, read_document, list_collections]
