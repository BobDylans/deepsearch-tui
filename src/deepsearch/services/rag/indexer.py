from __future__ import annotations

"""文档索引服务。

负责把各种格式的文档导入到 ChromaDB collection 中。

支持的文档格式：
- .md / .txt: 直接读取
- .pdf: 用 LangChain PyPDFLoader
- .py / .js / .ts / .json / .yaml: 直接读取，保留代码结构
- 其他文本: 尝试直接读取

分块策略：
- RecursiveCharacterTextSplitter
- chunk_size=1000, chunk_overlap=200
- 代码文件用更小的 chunk（500）
"""

import hashlib
from pathlib import Path
from typing import Any

from structlog.stdlib import get_logger

from deepsearch.config import AppSettings
from deepsearch.services.rag.client import RAGClient

logger = get_logger(__name__)

# 支持的文件扩展名
SUPPORTED_EXTENSIONS = {
    ".md", ".txt", ".rst",
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".sh", ".bash", ".fish",
    ".html", ".css", ".scss",
    ".sql",
    ".csv", ".tsv",
}

# 代码文件用更小的 chunk
CODE_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".sh", ".sql", ".html", ".css"}


class DocumentIndexer:
    """文档索引服务。

    职责：
    - 加载文档文件
    - 分块
    - 生成唯一 ID（防重复索引）
    - 写入 ChromaDB collection
    """

    def __init__(self, rag_client: RAGClient, settings: AppSettings):
        self._rag = rag_client
        self._settings = settings

    def index_file(
        self,
        file_path: str | Path,
        collection_name: str,
        metadata: dict[str, str] | None = None,
    ) -> int:
        """索引单个文件。

        Args:
            file_path: 文件路径
            collection_name: 目标 collection
            metadata: 额外元数据（source/type 等）

        Returns:
            索引的文档块数
        """
        path = Path(file_path)
        if not path.is_file():
            logger.warning("indexer_file_not_found", path=str(path))
            return 0

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            logger.warning("indexer_unsupported_extension", path=str(path), ext=ext)
            return 0

        # 加载文档内容
        text = self._load_file(path)
        if not text or not text.strip():
            logger.warning("indexer_empty_file", path=str(path))
            return 0

        # 分块
        chunks = self._split_text(text, ext)
        if not chunks:
            return 0

        # 生成唯一 ID（基于文件路径+内容 hash，防重复）
        file_meta = {
            "source": str(path),
            "file_name": path.name,
            "file_ext": ext,
            "type": "code" if ext in CODE_EXTENSIONS else "text",
            **(metadata or {}),
        }

        # 为每个 chunk 生成稳定 ID
        ids = []
        for i, chunk in enumerate(chunks):
            chunk_hash = hashlib.md5(f"{path}:{i}:{chunk[:100]}".encode()).hexdigest()
            ids.append(chunk_hash)

        # 写入 ChromaDB
        collection = self._rag.get_or_create_collection(collection_name)

        # 检查已存在的 ID，跳过已索引的
        try:
            existing = collection.get(ids=ids)
            existing_ids = set(existing.get("ids", []))
        except Exception:
            existing_ids = set()

        new_chunks = []
        new_ids = []
        new_metas = []
        for i, (chunk, chunk_id) in enumerate(zip(chunks, ids)):
            if chunk_id in existing_ids:
                continue
            new_chunks.append(chunk)
            new_ids.append(chunk_id)
            new_metas.append({**file_meta, "chunk_index": str(i)})

        if not new_chunks:
            logger.info("indexer_no_new_chunks", path=str(path), collection=collection_name)
            return 0

        collection.add(
            documents=new_chunks,
            ids=new_ids,
            metadatas=new_metas,
        )

        logger.info(
            "indexer_file_indexed",
            path=str(path),
            collection=collection_name,
            total_chunks=len(chunks),
            new_chunks=len(new_chunks),
            skipped=len(existing_ids),
        )
        return len(new_chunks)

    def index_directory(
        self,
        dir_path: str | Path,
        collection_name: str,
        metadata: dict[str, str] | None = None,
        recursive: bool = True,
    ) -> dict[str, int]:
        """索引目录下所有支持的文件。

        Args:
            dir_path: 目录路径
            collection_name: 目标 collection
            metadata: 额外元数据
            recursive: 是否递归子目录

        Returns:
            {"file_count": N, "chunk_count": M, "skipped": K}
        """
        path = Path(dir_path)
        if not path.is_dir():
            logger.warning("indexer_dir_not_found", path=str(path))
            return {"file_count": 0, "chunk_count": 0, "skipped": 0}

        # 收集所有支持的文件
        pattern = "**/*" if recursive else "*"
        files = [
            f for f in path.glob(pattern)
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        # 排除 .venv / node_modules / __pycache__ / .git
        files = [
            f for f in files
            if not any(part in {".venv", "node_modules", "__pycache__", ".git", ".langgraph_api"}
                       for part in f.parts)
        ]

        file_count = 0
        chunk_count = 0
        skipped = 0

        for f in files:
            chunks = self.index_file(f, collection_name, metadata)
            if chunks > 0:
                file_count += 1
                chunk_count += chunks
            else:
                skipped += 1

        logger.info(
            "indexer_directory_indexed",
            dir=str(path),
            collection=collection_name,
            file_count=file_count,
            chunk_count=chunk_count,
            skipped=skipped,
        )
        return {"file_count": file_count, "chunk_count": chunk_count, "skipped": skipped}

    def _load_file(self, path: Path) -> str:
        """加载文件内容。

        PDF 用 PyPDFLoader，其他直接读取文本。
        """
        if path.suffix.lower() == ".pdf":
            try:
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(str(path))
                pages = loader.load()
                return "\n\n".join(p.page_content for p in pages)
            except ImportError:
                logger.warning("indexer_pdf_no_loader", path=str(path))
                # 降级：尝试直接读取
                return path.read_text(encoding="utf-8", errors="ignore")
        else:
            # 直接读取文本文件
            return path.read_text(encoding="utf-8", errors="ignore")

    def _split_text(self, text: str, ext: str) -> list[str]:
        """分块。

        代码文件用更小的 chunk + 代码分隔符优先。
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        if ext in CODE_EXTENSIONS:
            # 代码文件：更小 chunk + 代码分隔符
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100,
                separators=["\nclass ", "\ndef ", "\nfunction ", "\n\n", "\n", " "],
            )
        else:
            # 文本文件：标准 chunk
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )

        return splitter.split_text(text)
