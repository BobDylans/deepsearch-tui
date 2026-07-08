from __future__ import annotations

"""Embedding 模型工厂。

支持两种 provider：
- openai: 走 OpenAI-compatible embedding API（默认）
- local: 走 HuggingFace sentence-transformers（本地，离线可用）

选择逻辑：
- settings.rag.embedding_provider == "openai" → OpenAI API
- settings.rag.embedding_provider == "local" → HuggingFace 本地模型
"""

from typing import Any

from structlog.stdlib import get_logger

from deepsearch.config import AppSettings

logger = get_logger(__name__)


def create_embedding(settings: AppSettings) -> Any:
    """创建 embedding 模型实例。

    返回的对象需要实现两个方法：
    - embed_documents(texts: list[str]) -> list[list[float]]
    - embed_query(text: str) -> list[float]

    ChromaDB 的 embedding_function 接口只需要这两个方法。
    """
    provider = settings.rag.embedding_provider

    if provider == "openai":
        return _create_openai_embedding(settings)
    elif provider == "local":
        return _create_local_embedding(settings)
    else:
        raise ValueError(f"不支持的 embedding provider: {provider}")


def _create_openai_embedding(settings: AppSettings):
    """创建 OpenAI-compatible embedding 模型。

    复用主模型的 base_url 和 api_key，避免单独配置。
    ChromaDB 需要 embedding function 有 name() 方法，
    所以用 chromadb.utils.embedding_functions.OpenAIEmbeddingFunction。
    """
    import chromadb.utils.embedding_functions as ef

    cfg = settings.rag
    base_url = cfg.embedding_base_url or settings.model.base_url
    # 去掉 base_url 末尾的 /v1，chromadb 会自己加 /embeddings
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    api_key = cfg.embedding_api_key or settings.model.api_key

    return ef.OpenAIEmbeddingFunction(
        api_key=api_key,
        api_base=base_url + "/v1",
        model_name=cfg.embedding_model,
    )


def _create_local_embedding(settings: AppSettings):
    """创建本地 embedding 模型。

    优先使用 sentence-transformers（PyTorch 后端，精度更好）。
    若未安装，降级到 ChromaDB 自带的 DefaultEmbeddingFunction（ONNX MiniLM，384 维）。
    两者维度一致，切换不影响已有数据。
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.rag.embedding_model,
            # CPU 推理，避免 GPU 内存占用
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except ImportError:
        # sentence-transformers 未安装，降级到 ChromaDB 自带 ONNX embedding
        import chromadb.utils.embedding_functions as ef

        logger = get_logger(__name__)
        logger.warning(
            "embedding_fallback_to_default",
            reason="sentence-transformers not installed, using ChromaDB DefaultEmbeddingFunction (ONNX MiniLM)",
        )
        return ef.DefaultEmbeddingFunction()
