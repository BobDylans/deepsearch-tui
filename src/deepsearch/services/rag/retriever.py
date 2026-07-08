from __future__ import annotations

"""检索服务：高层检索接口。

封装 RAGClient，提供：
- 查询改写（可选 LLM 改写）
- 多 collection 自动路由
- 结果格式化（prompt 注入格式）
"""

import asyncio
from typing import Any

from structlog.stdlib import get_logger

from deepsearch.config import AppSettings
from deepsearch.services.rag.client import RAGClient, get_rag_client

logger = get_logger(__name__)


class RetrievalService:
    """高层检索服务。

    封装 RAGClient，提供面向 agent 的检索接口。
    """

    def __init__(self, settings: AppSettings | None = None):
        """初始化检索服务。

        Args:
            settings: 应用配置。None 时自动加载。
        """
        if settings is None:
            from deepsearch.config import load_settings
            settings = load_settings()
        self._settings = settings
        self._rag: RAGClient = get_rag_client(settings)

    async def search(
        self,
        query: str,
        collections: list[str] | None = None,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """执行检索。

        Args:
            query: 检索查询文本
            collections: 指定 collection 列表。None 则搜索所有 collection。
            top_k: 返回结果数。None 则用配置默认值。
            where: metadata 过滤条件。

        Returns:
            [{"content": "...", "source": "...", "score": 0.89, "metadata": {...}}, ...]
        """
        k = top_k or self._settings.rag.default_top_k

        if collections:
            # 指定 collection：多 collection 并行检索
            results = await self._rag.search_multi(collections, query, k, where)
        else:
            # 未指定：搜索所有 collection
            # list_collections 是同步 API，用 to_thread 包装
            all_collections = await asyncio.to_thread(
                lambda: [c["name"] for c in self._rag.list_collections()]
            )
            if not all_collections:
                logger.warning("retrieval_no_collections")
                return []
            results = await self._rag.search_multi(all_collections, query, k, where)

        logger.info(
            "retrieval_search_done",
            query=query[:100],
            collections=collections or "all",
            result_count=len(results),
            top_score=results[0]["score"] if results else None,
        )
        return results

    def format_for_prompt(self, results: list[dict[str, Any]]) -> str:
        """把检索结果格式化为 prompt 注入文本。

        格式：
            [1] (score: 0.89) 来源: document.md
            <文档内容前 500 字>

            [2] (score: 0.85) 来源: code.py
            <文档内容前 500 字>
        """
        if not results:
            return ""

        formatted = []
        for i, doc in enumerate(results):
            content = doc.get("content", "")[:500]
            source = doc.get("source", "unknown")
            score = doc.get("score", 0)
            formatted.append(
                f"[{i + 1}] (score: {score:.3f}) 来源: {source}\n{content}"
            )
        return "\n\n".join(formatted)

    def format_sources(self, results: list[dict[str, Any]]) -> str:
        """格式化引用来源列表（用于回答末尾的引用溯源）。"""
        if not results:
            return ""

        lines = []
        for i, doc in enumerate(results):
            source = doc.get("source", "unknown")
            score = doc.get("score", 0)
            collection = doc.get("metadata", {}).get("collection", "")
            lines.append(f"[{i + 1}] {source} (score: {score:.3f}, collection: {collection})")
        return "\n".join(lines)

    def list_collections(self) -> list[dict[str, Any]]:
        """列出所有知识库。"""
        return self._rag.list_collections()

    def get_collection_info(self, name: str) -> dict[str, Any] | None:
        """获取单个 collection 信息。"""
        for c in self.list_collections():
            if c["name"] == name:
                return c
        return None
