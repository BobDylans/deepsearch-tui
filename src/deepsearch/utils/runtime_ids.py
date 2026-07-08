from __future__ import annotations

"""运行时 ID 解析 helper。

middleware 场景经常拿不到完整 config，需要多级 fallback。
"""

from typing import Any, Mapping


def resolve_run_id(
    *,
    runtime: Any | None = None,
    config: Mapping[str, Any] | None = None,
    default: str = "unknown-run",
) -> str:
    """解析当前运行的稳定 run_id。

    取值顺序：
    1. runtime.execution_info.run_id
    2. 显式 config["run_id"]
    3. 显式 config["configurable"]["run_id"]
    4. get_config()["run_id"]
    5. get_config()["configurable"]["run_id"]
    6. default
    """
    # 1. runtime.execution_info
    if runtime is not None:
        exec_info = getattr(runtime, "execution_info", None)
        if exec_info is not None:
            rid = getattr(exec_info, "run_id", "") or ""
            if rid:
                return rid

    # 2-3. 显式 config
    if isinstance(config, Mapping):
        rid = config.get("run_id", "")
        if rid:
            return str(rid)
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            rid = configurable.get("run_id", "")
            if rid:
                return str(rid)

    # 4-5. get_config() fallback
    try:
        from langgraph.config import get_config

        ctx_config = get_config()
    except Exception:
        ctx_config = None

    if isinstance(ctx_config, Mapping):
        rid = ctx_config.get("run_id", "")
        if rid:
            return str(rid)
        configurable = ctx_config.get("configurable")
        if isinstance(configurable, Mapping):
            rid = configurable.get("run_id", "")
            if rid:
                return str(rid)

    return default