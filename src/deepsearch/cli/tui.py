"""TUI 启动入口。

用法::

    uv run deepsearch-tui
    uv run deepsearch-tui --url http://127.0.0.1:8124
    python -m deepsearch.cli.tui
"""

from __future__ import annotations

import argparse
import logging
import sys

from deepsearch.tui.app import DeepSearchApp


def main() -> None:
    """TUI 启动入口。"""
    parser = argparse.ArgumentParser(
        description="DeepSearch TUI — 深度检索对话终端应用",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8123",
        help="LangGraph API server 地址 (默认: http://127.0.0.1:8123)",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别 (默认: WARNING)",
    )
    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,  # 日志输出到 stderr，不干扰 TUI
    )

    # 启动 TUI
    app = DeepSearchApp(base_url=args.url)
    app.run()


if __name__ == "__main__":
    main()
