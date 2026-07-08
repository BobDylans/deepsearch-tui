from __future__ import annotations

"""context_loader 节点：预取对话记忆 + 知识库元数据。

在 main 节点之前执行，填充 state 中的：
- conversation_memory_text: 滑动窗口+摘要的对话历史
- conversation_summary: 摘要缓存
- collections_metadata: 可用知识库列表
"""

import asyncio
from typing import Any

from structlog.stdlib import get_logger

from deepsearch.config import AppSettings, load_settings
from deepsearch.services.memory.summarizer import ConversationSummarizer

logger = get_logger(__name__)

_summarizer: ConversationSummarizer | None = None


def get_summarizer(settings: AppSettings | None = None) -> ConversationSummarizer:
    """获取 summarizer 单例。"""
    global _summarizer
    if _summarizer is None:
        if settings is None:
            settings = load_settings()
        _summarizer = ConversationSummarizer(settings)
    return _summarizer


async def context_loader_node(
    state: dict[str, Any],
    config: Any = None,
) -> dict[str, Any]:
    """预取对话记忆 + 知识库元数据。

    在 main 节点之前执行，填充 conversation_memory_text / conversation_summary / collections_metadata。
    fail-open：任何异常返回空值，不阻塞主对话。
    """
    messages = state.get("messages", [])
    cached_summary = state.get("conversation_summary", "")

    # 1. 构建记忆文本
    try:
        summarizer = get_summarizer()
        memory_text, new_summary = await summarizer.build_memory_text(
            messages,
            cached_summary=cached_summary,
        )
    except Exception as e:
        logger.warning("context_loader_memory_failed", error=str(e))
        memory_text = ""
        new_summary = cached_summary  # 保留旧缓存

    # 2. 加载知识库列表（ChromaDB 同步 API，用 to_thread 包装）
    try:
        from deepsearch.services.rag.retriever import RetrievalService

        service = RetrievalService()
        collections = await asyncio.to_thread(service.list_collections)
    except Exception as e:
        logger.warning("context_loader_collections_failed", error=str(e))
        collections = []

    logger.info(
        "context_loader_done",
        message_count=len(messages),
        memory_text_len=len(memory_text),
        has_summary=bool(new_summary),
        collection_count=len(collections),
    )

    return {
        "conversation_memory_text": memory_text,
        "conversation_summary": new_summary,
        "collections_metadata": collections,
    }