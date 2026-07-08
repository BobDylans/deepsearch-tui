#!/usr/bin/env python3
from __future__ import annotations

"""Project-local launcher for LangGraph CLI (dev mode)。

复用 family-agent 的 lang-dev.py 启动模式：
1. Windows event loop patch
2. 关闭 LangSmith
3. 准备运行态 .env
4. 注入日志变量
5. 应用 logging patch
6. 启动 langgraph dev server
"""

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deepsearch.cli.lang_common import (
    disable_langsmith_for_local_dev,
    load_runtime_env_for_launcher,
    prepare_runtime_env_for_launcher,
    use_selector_event_loop_on_windows,
)
from deepsearch.dev.langgraph_logging_patch import apply_patch


# 必须在任何 asyncio 事件循环被创建之前切到 SelectorEventLoop。
use_selector_event_loop_on_windows()
disable_langsmith_for_local_dev()
prepare_runtime_env_for_launcher()
# 必须在 import 上游 CLI 之前把运行态 .env load 到当前进程。
load_runtime_env_for_launcher()
# 提前打 logging patch，让 langgraph_api.logging 在正确的 env 下初始化。
apply_patch()

from langgraph_cli.cli import cli


def main() -> int:
    """启动 langgraph dev server。"""
    # 幂等重入。
    apply_patch()
    if sys.argv[0].endswith("-script.pyw"):
        sys.argv[0] = sys.argv[0][:-11]
    elif sys.argv[0].endswith(".exe"):
        sys.argv[0] = sys.argv[0][:-4]
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
