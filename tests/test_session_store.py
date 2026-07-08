"""SessionStore 本地会话存储测试。"""

import json
from pathlib import Path
from deepsearch.tui.session_store import SessionStore


def test_load_nonexistent_file(tmp_path):
    """文件不存在时返回空 store。"""
    store = SessionStore.load(tmp_path / "nonexistent.json")
    assert store.get_active() is None
    assert store.list_sessions() == []


def test_add_session_and_save(tmp_path):
    """添加会话并保存。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "关于TUI的对话")
    store.save()

    # 重新加载
    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["thread_id"] == "thread-1"
    assert sessions[0]["title"] == "关于TUI的对话"


def test_set_active(tmp_path):
    """设置活跃会话。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "对话1")
    store.add_session("thread-2", "对话2")
    store.set_active("thread-2")
    store.save()

    store2 = SessionStore.load(path)
    assert store2.get_active() == "thread-2"


def test_list_sessions_sorted_by_last_active(tmp_path):
    """会话列表按最后活跃时间降序。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "旧对话")
    store.update_last_active("thread-1")
    store.add_session("thread-2", "新对话")
    store.update_last_active("thread-2")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert sessions[0]["thread_id"] == "thread-2"  # 更新的在前
    assert sessions[1]["thread_id"] == "thread-1"


def test_update_last_active(tmp_path):
    """更新最后活跃时间。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "对话")
    store.update_last_active("thread-1")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert sessions[0]["last_active"]  # 非空


def test_generate_title():
    """从首条消息生成标题。"""
    assert SessionStore.generate_title("这是一个关于TUI架构的很长的问题") == "这是一个关于TUI架构的很长的问题"[:20]
    assert SessionStore.generate_title("短问题") == "短问题"
    assert SessionStore.generate_title("") == "新对话"


def test_add_session_does_not_duplicate(tmp_path):
    """重复添加同一 thread_id 不创建副本，只更新。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "标题1")
    store.add_session("thread-1", "新标题")
    store.save()

    store2 = SessionStore.load(path)
    sessions = store2.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "新标题"