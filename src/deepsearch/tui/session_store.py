from __future__ import annotations

"""本地会话存储。

管理 thread_id 列表和活跃会话，持久化到 JSON 文件。
TUI 重启后恢复上次对话的上下文。
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from structlog.stdlib import get_logger

logger = get_logger(__name__)

DEFAULT_STORAGE_PATH = Path.home() / ".local" / "share" / "deepsearch-tui" / "sessions.json"
TITLE_MAX_LENGTH = 20


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class SessionStore:
    """本地会话存储管理器。

    数据结构::

        {
            "active_thread_id": "abc-123" | null,
            "sessions": [
                {"thread_id": "...", "title": "...", "created_at": "...", "last_active": "..."}
            ]
        }
    """

    def __init__(self, path: Path | None = None):
        self._path = path or DEFAULT_STORAGE_PATH
        self._active_thread_id: str | None = None
        self._sessions: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(cls, path: Path | None = None) -> SessionStore:
        """从文件加载，不存在则返回空 store。"""
        store = cls(path=path)
        try:
            if store._path.exists():
                data = json.loads(store._path.read_text(encoding="utf-8"))
                store._active_thread_id = data.get("active_thread_id")
                for s in data.get("sessions", []):
                    tid = s.get("thread_id", "")
                    if tid:
                        store._sessions[tid] = s
        except Exception as e:
            logger.warning("session_store_load_failed", error=str(e))
        return store

    def save(self) -> None:
        """写入文件（原子写：先写 tmp 再 rename）。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "active_thread_id": self._active_thread_id,
            "sessions": list(self._sessions.values()),
        }
        tmp_path = self._path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp_path), str(self._path))
        except Exception as e:
            logger.error("session_store_save_failed", error=str(e))

    def add_session(self, thread_id: str, title: str = "") -> None:
        """添加或更新会话。重复 thread_id 只更新不创建副本。"""
        if thread_id in self._sessions:
            if title:
                self._sessions[thread_id]["title"] = title
        else:
            now = _utc_now_iso()
            self._sessions[thread_id] = {
                "thread_id": thread_id,
                "title": title or "新对话",
                "created_at": now,
                "last_active": now,
            }

    def set_active(self, thread_id: str) -> None:
        """设置活跃会话。"""
        self._active_thread_id = thread_id
        if thread_id not in self._sessions:
            self.add_session(thread_id)

    def update_last_active(self, thread_id: str) -> None:
        """更新最后活跃时间。"""
        if thread_id in self._sessions:
            self._sessions[thread_id]["last_active"] = _utc_now_iso()

    def list_sessions(self) -> list[dict[str, Any]]:
        """返回会话列表，按最后活跃时间降序。"""
        sessions = list(self._sessions.values())
        sessions.sort(key=lambda s: s.get("last_active", ""), reverse=True)
        return sessions

    def get_active(self) -> str | None:
        """返回活跃 thread_id。"""
        return self._active_thread_id

    def clear_active(self) -> None:
        """清除活跃会话标记。"""
        self._active_thread_id = None

    @staticmethod
    def generate_title(first_message: str) -> str:
        """从首条消息截取前 20 字符作为标题。"""
        if not first_message.strip():
            return "新对话"
        return first_message[:TITLE_MAX_LENGTH]