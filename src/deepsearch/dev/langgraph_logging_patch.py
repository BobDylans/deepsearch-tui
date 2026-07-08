from __future__ import annotations

"""精简版 logging patch for LangGraph CLI/runtime。

复用 family-agent 的 structlog 日志框架，删除钉钉告警和复杂轮转策略。
只保留：
1. structlog ConsoleRenderer 配置
2. root logger bootstrap handler（防止上游 basicConfig 抢占）
3. LOG_LEVEL / LOG_PATH 支持
"""

import functools
import logging
import logging.handlers
import os
import sys
from pathlib import Path

from structlog.dev import Column, ConsoleRenderer


def _get_log_level() -> str:
    """从环境变量读取日志级别，默认 INFO。"""
    return os.environ.get("LOG_LEVEL", "INFO").upper()


def _get_log_path() -> str | None:
    """从环境变量读取日志文件路径，空则不写文件。"""
    path = os.environ.get("LOG_PATH", "").strip()
    return path if path else None


def _build_console_renderer() -> ConsoleRenderer:
    """构建 structlog 控制台渲染器。"""
    use_colors = sys.stderr.isatty() if hasattr(sys.stderr, "isatty") else False
    log_json = os.environ.get("LOG_JSON", "").strip().lower() in {"1", "true", "yes"}
    if log_json:
        return None  # JSON 模式由 structlog.processors.JSONRenderer 处理
    return ConsoleRenderer(
        colors=use_colors,
        level_styles=ConsoleRenderer._level_styles_default if use_colors else None,
    )


def _configure_structlog() -> None:
    """配置 structlog 的默认 processor 链。"""
    import structlog

    renderer = _build_console_renderer()
    if renderer is None:
        # JSON 模式
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=True,
        )
    else:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                renderer,
            ],
            wrapper_class=structlog.make_filtering_bound_logger(
                getattr(logging, _get_log_level(), logging.INFO)
            ),
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=True,
        )


def _configure_file_logging() -> None:
    """如果 LOG_PATH 设置了，追加文件 handler。"""
    log_path = _get_log_path()
    if not log_path:
        return

    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.WatchedFileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(getattr(logging, _get_log_level(), logging.INFO))
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.addHandler(file_handler)


@functools.lru_cache(maxsize=1)
def apply_patch() -> None:
    """应用日志 patch。

    幂等：重复调用安全（lru_cache 保证只执行一次）。

    执行顺序：
    1. 配置 structlog
    2. 给 root logger 装 bootstrap handler（阻止上游 basicConfig 抢占）
    3. 配置文件日志（如果 LOG_PATH 设置了）

    必须在 `langgraph_api.logging` import 之前调用，否则上游的
    `logging.basicConfig(level=INFO)` 会先抢占 root logger 配置。
    """
    _configure_structlog()

    # 给 root logger 装一个 NullHandler 作为 bootstrap，
    # 阻止 langgraph_api 的 basicConfig 抢占 root 配置。
    root = logging.getLogger()
    if not any(getattr(h, "_deepsearch_bootstrap", False) for h in root.handlers):
        bootstrap = logging.NullHandler()
        bootstrap._deepsearch_bootstrap = True  # type: ignore[attr-defined]
        root.addHandler(bootstrap)

    root.setLevel(getattr(logging, _get_log_level(), logging.INFO))

    _configure_file_logging()
