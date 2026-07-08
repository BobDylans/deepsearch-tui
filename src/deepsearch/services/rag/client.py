from __future__ import annotations

"""ChromaDB 封装：多 collection + metadata filtering。

核心能力：
1. 持久化存储（PersistentClient，重启不丢）
2. 多 collection 管理（按知识域隔离）
3. metadata filtering（ChromaDB where 子句）
4. 多 collection 并行检索
5. 结果格式化（含 source/score/metadata）

为什么用 ChromaDB：
- 5 个调研项目里 4 个用 ChromaDB
- 原生支持多 collection + metadata filtering
- 本地持久化，无需外部数据库
- 和 LangChain 生态无缝集成
"""

import asyncio
from pathlib import Path
from typing import Any

import chromadb
from structlog.stdlib import get_logger

from deepsearch.config import AppSettings

logger = get_logger(__name__)


class RAGClient:
    """ChromaDB 封装客户端。

    生命周期：
    - 进程级单例（通过 get_rag_client 获取）
    - 首次创建时初始化 PersistentClient + embedding function
    - collection 按需创建，不预建
    """

    def __init__(self, settings: AppSettings):
        """初始化 ChromaDB 客户端。

        Args:
            settings: 应用配置，读取 rag.persist_dir / rag.distance_metric
        """
        self._settings = settings
        persist_dir = Path(settings.rag.persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        # embedding function 延迟创建（首次检索时才加载模型）
        self._embedding_fn: Any | None = None
        self._embedding_created = False

        # ChromaDB PersistentClient：重启不丢数据
        self._client = chromadb.PersistentClient(path=str(persist_dir))

        logger.info(
            "rag_client_initialized",
            persist_dir=str(persist_dir),
            distance_metric=settings.rag.distance_metric,
        )

    def _get_embedding_function(self):
        """延迟创建 embedding function。

        首次调用时创建，后续复用。
        延迟是因为 embedding 模型加载较慢（尤其是本地模型），不想在启动期阻塞。
        """
        if not self._embedding_created:
            from deepsearch.services.embedding import create_embedding

            self._embedding_fn = create_embedding(self._settings)
            self._embedding_created = True
            logger.info(
                "rag_embedding_loaded",
                provider=self._settings.rag.embedding_provider,
                model=self._settings.rag.embedding_model,
            )
        return self._embedding_fn

    def get_or_create_collection(
        self,
        name: str,
        metadata: dict[str, str] | None = None,
    ) -> chromadb.Collection:
        """获取或创建 collection。

        Args:
            name: collection 名称（如 "gas_knowledge"、"recipe"）
            metadata: collection 元数据，主要是距离度量

        Returns:
            ChromaDB Collection 对象
        """
        # 默认使用配置的距离度量
        distance = self._settings.rag.distance_metric
        collection_metadata = metadata or {"hnsw:space": distance}
        # 如果 metadata 没指定距离，补上
        if "hnsw:space" not in collection_metadata:
            collection_metadata["hnsw:space"] = distance

        return self._client.get_or_create_collection(
            name=name,
            metadata=collection_metadata,
            embedding_function=self._get_embedding_function(),
        )

    def list_collections(self) -> list[dict[str, Any]]:
        """列出所有 collection 及文档数。

        Returns:
            [{"name": "...", "document_count": N}, ...]
        """
        collections = self._client.list_collections()
        result = []
        for c in collections:
            try:
                count = c.count()
            except Exception:
                count = 0
            result.append({"name": c.name, "document_count": count})
        return result

    def delete_collection(self, name: str) -> bool:
        """删除 collection。"""
        try:
            self._client.delete_collection(name)
            logger.info("rag_collection_deleted", name=name)
            return True
        except Exception as e:
            logger.error("rag_collection_delete_failed", name=name, error=str(e))
            return False

    async def search(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """单 collection 向量检索。

        Args:
            collection_name: 知识库名称
            query: 检索查询文本
            top_k: 返回结果数
            where: metadata 过滤条件（ChromaDB where 子句）

        Returns:
            [{"content": "...", "source": "...", "score": 0.89, "metadata": {...}}, ...]
        """
        try:
            collection = self.get_or_create_collection(collection_name)
        except Exception as e:
            logger.error(
                "rag_search_collection_error",
                collection=collection_name,
                error=str(e),
            )
            return []

        # ChromaDB 的 query 是同步的，用 run_in_executor 包装成 async
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None,
            lambda: collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where,
            ),
        )

        return self._format_results(results, collection_name)

    async def search_multi(
        self,
        collection_names: list[str],
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """多 collection 并行检索。

        并行检索所有 collection，合并结果后按 score 降序排序。

        Args:
            collection_names: 要检索的 collection 名称列表
            query: 检索查询文本
            top_k: 每个 collection 返回的结果数
            where: metadata 过滤条件

        Returns:
            合并后的结果列表，按 score 降序
        """
        tasks = [self.search(c, query, top_k, where) for c in collection_names]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        merged = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(
                    "rag_multi_search_error",
                    collection=collection_names[i],
                    error=str(result),
                )
                continue
            merged.extend(result)

        # 按 score 降序排序
        merged.sort(key=lambda d: d.get("score", 0), reverse=True)
        return merged

    def _format_results(
        self,
        raw_results: dict[str, Any],
        collection_name: str,
    ) -> list[dict[str, Any]]:
        """把 ChromaDB 原始结果格式化为统一结构。

        ChromaDB query 返回格式：
        {
            "ids": [["id1", "id2", ...]],
            "documents": [["content1", "content2", ...]],
            "metadatas": [[{...}, {...}, ...]],
            "distances": [[0.1, 0.2, ...]],  # 越小越相似
        }

        转换为：
        [{"content": "...", "source": "...", "score": 0.89, "metadata": {...}}, ...]
        """
        # ChromaDB 的 distances 是距离（越小越相似），转换为相似度分数（越大越相似）
        # 对于 cosine：score = 1 - distance
        # 对于 l2：score = 1 / (1 + distance)
        distance_metric = self._settings.rag.distance_metric

        documents = raw_results.get("documents", [[]])
        metadatas = raw_results.get("metadatas", [[]])
        distances = raw_results.get("distances", [[]])
        ids = raw_results.get("ids", [[]])

        if not documents or not documents[0]:
            return []

        result = []
        docs = documents[0]
        metas = metadatas[0] if metadatas else [{}] * len(docs)
        dists = distances[0] if distances else [0] * len(docs)
        id_list = ids[0] if ids else [""] * len(docs)

        for i, doc in enumerate(docs):
            dist = dists[i] if i < len(dists) else 0
            # 距离转相似度
            if distance_metric == "cosine":
                score = 1.0 - dist
            elif distance_metric == "l2":
                score = 1.0 / (1.0 + dist)
            else:  # ip (inner product)
                score = dist

            meta = metas[i] if i < len(metas) else {}
            # 确保 collection 和 source 都在 metadata 里
            meta.setdefault("collection", collection_name)
            source = meta.get("source", meta.get("file_path", collection_name))

            result.append(
                {
                    "id": id_list[i] if i < len(id_list) else "",
                    "content": doc,
                    "source": source,
                    "score": round(score, 4),
                    "metadata": meta,
                }
            )

        return result


# ===== 进程级单例 =====

_rag_client: RAGClient | None = None


def get_rag_client(settings: AppSettings | None = None) -> RAGClient:
    """获取 RAG 客户端单例。

    首次调用时创建，后续复用。
    settings 只在首次创建时使用。
    """
    global _rag_client
    if _rag_client is None:
        if settings is None:
            from deepsearch.config import load_settings

            settings = load_settings()
        _rag_client = RAGClient(settings)
    return _rag_client
