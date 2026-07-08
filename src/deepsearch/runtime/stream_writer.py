from __future__ import annotations

"""Root stream writer ContextVar 管理。

middleware / thinking / analytics 通过 get_root_stream_writer() 取 writer，
在 graph 入口节点设置 root writer，确保 custom events 能冒泡到 SSE。
"""

from contextvars import ContextVar, Token
from typing import Any


_root_stream_writer_var: ContextVar[Any | None] = ContextVar(
    "_root_stream_writer_var", default=None
)


def set_root_stream_writer(writer: Any | None) -> Token[Any | None]:
    """安装当前执行上下文的 root stream writer。"""
    return _root_stream_writer_var.set(writer)


def get_root_stream_writer() -> Any | None:
    """返回当前 root stream writer，未安装则返回 None。"""
    return _root_stream_writer_var.get()


def reset_root_stream_writer(token: Token[Any | None]) -> None:
    """恢复到之前的 root stream writer。"""
    _root_stream_writer_var.reset(token)