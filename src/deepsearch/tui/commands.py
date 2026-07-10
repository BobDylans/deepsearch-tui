"""TUI 斜杠命令处理器。

支持的命令：
  /index <path> <collection>   索引文件/目录到知识库
  /collections                 列出所有知识库
  /delete <collection>         删除知识库
  /help                        显示可用命令
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from structlog.stdlib import get_logger

logger = get_logger(__name__)

# 命令描述
COMMANDS: dict[str, str] = {
    "index": "索引文件/目录到知识库。用法: /index <path> <collection>",
    "collections": "列出所有知识库",
    "delete": "删除知识库。用法: /delete <collection>",
    "help": "显示可用命令",
}


def parse_command(text: str) -> tuple[str, list[str]] | None:
    """解析斜杠命令。

    Returns:
        (command_name, args) 如果是有效命令，否则 None。
    """
    text = text.strip()
    if not text.startswith("/"):
        return None

    parts = text[1:].split()
    if not parts:
        return None

    cmd = parts[0].lower()
    if cmd not in COMMANDS:
        return None

    return cmd, parts[1:]


def _get_chat_log(app: Any) -> Any:
    """从 app 获取 ChatLog widget。"""
    return app.query_one("ChatLog") if hasattr(app, "query_one") else None


async def handle_command(text: str, app: Any) -> bool:
    """处理斜杠命令。

    Returns:
        True 如果是命令已处理，False 如果不是命令。
    """
    parsed = parse_command(text)
    if parsed is None:
        return False

    cmd, args = parsed
    chat_log = _get_chat_log(app)

    if cmd == "help":
        _render_help(chat_log)
        return True

    if cmd == "collections":
        await _handle_collections(chat_log, app)
        return True

    if cmd == "index":
        await _handle_index(chat_log, app, args)
        return True

    if cmd == "delete":
        await _handle_delete(chat_log, app, args)
        return True

    return False


def _render_help(chat_log: Any) -> None:
    """渲染命令列表。"""
    lines = ["可用命令:"]
    for name, desc in COMMANDS.items():
        lines.append(f"  /{name} — {desc}")
    lines.append("")
    lines.append("提示: 非 / 开头的输入将作为对话消息发送给 AI")
    if chat_log:
        chat_log.render_system("\n".join(lines))


async def _handle_collections(chat_log: Any, app: Any) -> None:
    """列出所有知识库。"""
    from deepsearch.services.rag.retriever import RetrievalService

    try:
        service = RetrievalService()
        collections = await asyncio.to_thread(service.list_collections)
    except Exception as e:
        if chat_log:
            chat_log.render_system(f"❌ 获取知识库列表失败: {e}")
        return

    if not collections:
        if chat_log:
            chat_log.render_system("当前没有知识库。\n用 /index <path> <collection> 创建知识库")
        return

    lines = [f"可用知识库（{len(collections)} 个）:"]
    for c in collections:
        lines.append(f"  📚 {c['name']}: {c['document_count']} 个文档块")
    if chat_log:
        chat_log.render_system("\n".join(lines))


async def _handle_index(chat_log: Any, app: Any, args: list[str]) -> None:
    """索引文件/目录到知识库。"""
    if len(args) < 2:
        if chat_log:
            chat_log.render_system("用法: /index <path> <collection>\n例如: /index ./docs api_docs")
        return

    path = os.path.abspath(args[0])
    collection = args[1]

    if not os.path.exists(path):
        if chat_log:
            chat_log.render_system(f"❌ 路径不存在: {path}")
        return

    from deepsearch.config import load_settings
    from deepsearch.services.rag.client import get_rag_client
    from deepsearch.services.rag.indexer import DocumentIndexer

    if app and hasattr(app, "notify"):
        app.notify(f"正在索引 {path} → {collection}...", timeout=3)

    try:
        settings = load_settings()
        rag = get_rag_client(settings)
        indexer = DocumentIndexer(rag, settings)

        if os.path.isfile(path):
            count = await asyncio.to_thread(indexer.index_file, path, collection)
            if chat_log:
                chat_log.render_system(f"✅ 索引完成: {path}\n  collection: {collection}\n  新增文档块: {count}")
        elif os.path.isdir(path):
            result = await asyncio.to_thread(indexer.index_directory, path, collection, None, True)
            if chat_log:
                chat_log.render_system(
                    f"✅ 索引完成: {path}\n"
                    f"  collection: {collection}\n"
                    f"  索引文件数: {result['file_count']}\n"
                    f"  新增文档块: {result['chunk_count']}\n"
                    f"  跳过文件数: {result['skipped']}"
                )
    except Exception as e:
        logger.error("index_command_failed", error=str(e), exc_info=True)
        if chat_log:
            chat_log.render_system(f"❌ 索引失败: {e}")


async def _handle_delete(chat_log: Any, app: Any, args: list[str]) -> None:
    """删除知识库。"""
    if not args:
        if chat_log:
            chat_log.render_system("用法: /delete <collection>")
        return

    collection = args[0]

    from deepsearch.config import load_settings
    from deepsearch.services.rag.client import get_rag_client

    try:
        settings = load_settings()
        rag = get_rag_client(settings)
        success = await asyncio.to_thread(rag.delete_collection, collection)
        if chat_log:
            if success:
                chat_log.render_system(f"✅ 已删除知识库: {collection}")
            else:
                chat_log.render_system(f"❌ 删除失败: {collection}（可能不存在）")
    except Exception as e:
        if chat_log:
            chat_log.render_system(f"❌ 删除失败: {e}")