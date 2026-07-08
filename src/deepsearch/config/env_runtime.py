from __future__ import annotations

"""运行态 `.env` 生成辅助逻辑。

复用自 family-agent，逻辑不变：
1. 只有显式提供 `RUN_ENV` 时才执行运行态 `.env` 重建；
2. `.env.base` 是稳定基线；
3. `.env.<RUN_ENV>` 是场景差异 overlay；
4. `.env` 是有明确场景时生成的运行态产物，缺少场景时保持原样。

唯一差异：deepsearch 源码在 `src/deepsearch/` 下，比 family-agent 多一层 `src`，
所以 repo_root 推导从 parents[2] 改为 parents[3]。
"""

import os
from pathlib import Path


def repo_root_from_path(path: Path | None = None) -> Path:
    """根据当前模块位置推导仓库根目录。

    deepsearch 源码路径: <repo>/src/deepsearch/config/env_runtime.py
    所以 parents[3] 才是 repo root。
    """
    current_path = path or Path(__file__).resolve()
    return current_path.parents[3]


def prepare_runtime_env(
    *,
    repo_root: Path,
    run_env: str | None = None,
) -> Path:
    """在显式场景存在时按 `.env.base + .env.<RUN_ENV>` 重建运行态 `.env`。

    关键约束：
    - 未取到 `RUN_ENV` 时不做任何合并，避免默认值误覆盖当前 `.env`；
    - 取到 `RUN_ENV` 时每次都从 `.env.base` 全量重建，避免 restart 重复叠加；
    - `.env.base` 缺失时直接失败，避免半配置启动。
    - `.env.<RUN_ENV>` 缺失时直接失败，避免静默丢失场景配置。
    """

    resolved_run_env = (run_env if run_env is not None else os.environ.get("RUN_ENV"))
    base_file = repo_root / ".env.base"
    runtime_file = repo_root / ".env"

    if resolved_run_env is None or resolved_run_env.strip() == "":
        return runtime_file

    resolved_run_env = resolved_run_env.strip()
    overlay_file = repo_root / f".env.{resolved_run_env}"

    if not base_file.is_file():
        raise FileNotFoundError(f"Missing required base env file: {base_file}")
    if not overlay_file.is_file():
        raise FileNotFoundError(f"Missing required overlay env file: {overlay_file}")

    base_text = base_file.read_text(encoding="utf-8")
    runtime_file.write_text(base_text, encoding="utf-8")

    with runtime_file.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        handle.write(f"# ---- overlay:{resolved_run_env} ----\n")
        handle.write(overlay_file.read_text(encoding="utf-8"))

    return runtime_file


def prepare_runtime_env_for_current_repo(*, run_env: str | None = None) -> Path:
    """为当前仓库重建运行态 `.env`，供 CLI/脚本直接调用。"""

    return prepare_runtime_env(repo_root=repo_root_from_path(), run_env=run_env)
