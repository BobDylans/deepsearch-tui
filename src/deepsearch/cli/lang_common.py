from __future__ import annotations

"""Launcher helpers shared by DeepSearch LangGraph-related CLIs。

复用 family-agent 的公共 launcher 逻辑，替换 import 路径。
"""

import logging
import os
import sys
from pathlib import Path

from deepsearch.config.env_runtime import prepare_runtime_env_for_current_repo


def use_selector_event_loop_on_windows() -> None:
    """在 Windows 上强制 uvicorn 使用 SelectorEventLoop。

    psycopg（async 模式）不支持 Windows 默认的 ProactorEventLoop。
    必须在 uvicorn.run() 调用前执行。幂等。
    """
    if sys.platform != "win32":
        return

    import asyncio

    try:
        import uvicorn.loops.asyncio as _ula
        import uvicorn.loops.auto as _ulauto
    except ImportError:
        if not isinstance(
            asyncio.get_event_loop_policy(), asyncio.WindowsSelectorEventLoopPolicy
        ):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        return

    if getattr(_ula.asyncio_loop_factory, "_deepsearch_patched", False) and getattr(
        _ulauto.auto_loop_factory, "_deepsearch_patched", False
    ):
        return

    _orig = _ula.asyncio_loop_factory

    def _patched(use_subprocess: bool = False):  # type: ignore[no-untyped-def]
        return asyncio.SelectorEventLoop

    _patched._deepsearch_patched = True  # type: ignore[attr-defined]
    _patched._deepsearch_orig = _orig  # type: ignore[attr-defined]
    _ula.asyncio_loop_factory = _patched
    _ulauto.auto_loop_factory = _patched
    _ulauto.auto_loop_factory._deepsearch_patched = True  # type: ignore[attr-defined]


def disable_langsmith_for_local_dev() -> None:
    """本地开发默认关闭 LangSmith，减少无关 trace/429 噪音。

    需要显式保留时，设置 `DEEPSEARCH_ENABLE_LANGSMITH=true`。
    """
    if os.environ.get("DEEPSEARCH_ENABLE_LANGSMITH", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return

    for env_name in (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
    ):
        os.environ[env_name] = "false"

    for env_name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        os.environ.pop(env_name, None)

    logging.getLogger("langsmith.client").setLevel(logging.ERROR)


def prepare_runtime_env_for_launcher() -> None:
    """统一在各类启动入口前准备运行态 `.env`。"""
    prepare_runtime_env_for_current_repo()


_IMPORT_TIME_LOG_ENV_KEYS = (
    "LOG_LEVEL",
    "LOG_JSON",
    "LOG_COLOR",
    "LOG_PATH",
)


def load_runtime_env_for_launcher() -> None:
    """把运行态 `.env` 中少量 import-time 敏感的日志变量注入当前进程。

    只同步极少数日志相关 key，不全量 load .env，避免污染 launcher 语义。
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        return

    runtime_env = Path(".env")
    if not runtime_env.is_file():
        return

    values = dotenv_values(runtime_env)
    for key in _IMPORT_TIME_LOG_ENV_KEYS:
        value = values.get(key)
        if value is None:
            continue
        os.environ.setdefault(key, value)
