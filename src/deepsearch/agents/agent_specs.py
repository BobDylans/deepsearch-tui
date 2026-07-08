from __future__ import annotations

"""Agent spec：agent 静态配置。

Phase 2 精简版：只有一个 main agent，没有 need/supply specialist。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MainAgentSpec:
    """主对话 agent 静态配置。"""

    agent_name: str = "deepsearch_main"
    domain: str = "search"
    graph_scope: str = "main"


MAIN_AGENT_SPEC = MainAgentSpec()
