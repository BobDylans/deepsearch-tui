from __future__ import annotations

"""文档索引 CLI 命令。

用法:
  deepsearch-index <path> <collection>          # 索引文件/目录到指定 collection
  deepsearch-index --list                        # 列出所有 collection
  deepsearch-index --delete <collection>         # 删除 collection
"""

import argparse
import sys

from deepsearch.config import load_settings
from deepsearch.services.rag.client import get_rag_client
from deepsearch.services.rag.indexer import DocumentIndexer


def main() -> int:
    """索引 CLI 入口。"""
    parser = argparse.ArgumentParser(
        prog="deepsearch-index",
        description="DeepSearch 文档索引工具",
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="要索引的文件或目录路径",
    )
    parser.add_argument(
        "collection",
        nargs="?",
        help="目标知识库名称",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有知识库",
    )
    parser.add_argument(
        "--delete",
        metavar="COLLECTION",
        help="删除指定知识库",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="不递归子目录（仅索引目录顶层）",
    )

    args = parser.parse_args()

    settings = load_settings()

    # --list 模式
    if args.list:
        rag = get_rag_client(settings)
        collections = rag.list_collections()
        if not collections:
            print("当前没有知识库。")
            print("用法: deepsearch-index <path> <collection>")
            return 0
        print("可用知识库:")
        for c in collections:
            print(f"  {c['name']}: {c['document_count']} 个文档块")
        return 0

    # --delete 模式
    if args.delete:
        rag = get_rag_client(settings)
        if rag.delete_collection(args.delete):
            print(f"已删除知识库: {args.delete}")
            return 0
        else:
            print(f"删除失败: {args.delete}", file=sys.stderr)
            return 1

    # 索引模式
    if not args.path or not args.collection:
        parser.error("索引模式需要 <path> 和 <collection> 两个参数")

    rag = get_rag_client(settings)
    indexer = DocumentIndexer(rag, settings)

    import os
    path = os.path.abspath(args.path)

    if os.path.isfile(path):
        count = indexer.index_file(path, args.collection)
        print(f"索引完成: {path}")
        print(f"  collection: {args.collection}")
        print(f"  新增文档块: {count}")
    elif os.path.isdir(path):
        result = indexer.index_directory(
            path,
            args.collection,
            recursive=not args.no_recursive,
        )
        print(f"索引完成: {path}")
        print(f"  collection: {args.collection}")
        print(f"  索引文件数: {result['file_count']}")
        print(f"  新增文档块: {result['chunk_count']}")
        print(f"  跳过文件数: {result['skipped']}")
    else:
        print(f"错误: 路径不存在: {path}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
