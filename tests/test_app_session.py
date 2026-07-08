"""DeepSearchApp 会话持久化集成测试。"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from deepsearch.tui.app import DeepSearchApp
from deepsearch.tui.session_store import SessionStore


def _make_mock_client(healthy=True, thread_id=None, restore_messages=None):
    """创建完整的 mock client，包括 close() 用于 on_unmount。"""
    client = MagicMock()
    client.base_url = "http://test:8123"
    client.health_check = AsyncMock(return_value=healthy)
    client.close = AsyncMock()
    client.restore_session = AsyncMock(return_value=restore_messages or [])
    client.thread_id = thread_id
    client.run_id = None
    return client


def test_app_has_session_store():
    """App 初始化时创建 SessionStore。"""
    app = DeepSearchApp()
    assert hasattr(app, "session_store")
    assert app.session_store is not None
    assert isinstance(app.session_store, SessionStore)


def test_session_store_clear_active(tmp_path):
    """SessionStore.clear_active() 清除活跃会话标记。"""
    path = tmp_path / "sessions.json"
    store = SessionStore.load(path)
    store.add_session("thread-1", "对话1")
    store.set_active("thread-1")
    assert store.get_active() == "thread-1"

    store.clear_active()
    assert store.get_active() is None


async def test_restore_last_session_no_active():
    """无活跃会话时 _restore_last_session 不做任何事。"""
    app = DeepSearchApp()
    app.client = _make_mock_client()
    app.session_store = SessionStore()

    await app._restore_last_session()

    app.client.restore_session.assert_not_called()


async def test_restore_last_session_with_active(tmp_path):
    """有活跃会话时 _restore_last_session 拉取历史并设置 thread_id。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)
    store.add_session("thread-123", "测试对话")
    store.set_active("thread-123")
    store.save()

    app = DeepSearchApp()
    app.session_store = SessionStore.load(store_path)
    app.client = _make_mock_client(
        healthy=True,
        thread_id=None,
        restore_messages=[
            {"role": "user", "content": "你好", "tool_calls": []},
            {"role": "ai", "content": "你好！", "tool_calls": []},
        ],
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        await asyncio.sleep(0.5)
        await pilot.pause()

        # 验证 restore_session 被调用
        app.client.restore_session.assert_called_with("thread-123")
        # 验证 thread_id 被设置
        assert app.client.thread_id == "thread-123"


async def test_restore_last_session_server_unhealthy(tmp_path):
    """server 不可达时不尝试恢复。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)
    store.add_session("thread-123", "测试对话")
    store.set_active("thread-123")
    store.save()

    app = DeepSearchApp()
    app.session_store = SessionStore.load(store_path)
    app.client = _make_mock_client(healthy=False, thread_id=None)

    async with app.run_test() as pilot:
        await pilot.pause()
        await asyncio.sleep(0.3)
        await pilot.pause()

        # server 不可达，不应调用 restore_session
        app.client.restore_session.assert_not_called()


def test_record_session(tmp_path):
    """_record_session 记录会话到 SessionStore。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)

    app = DeepSearchApp()
    app.session_store = store
    app.client = _make_mock_client(thread_id="thread-new")

    # 首次调用：创建新会话
    app._record_session("测试问题")

    assert app.session_store.get_active() == "thread-new"
    sessions = app.session_store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["thread_id"] == "thread-new"
    assert sessions[0]["title"] == "测试问题"


def test_record_session_no_thread_id(tmp_path):
    """无 thread_id 时 _record_session 不做任何事。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)

    app = DeepSearchApp()
    app.session_store = store
    app.client = _make_mock_client(thread_id=None)

    app._record_session("测试问题")

    assert app.session_store.get_active() is None
    assert app.session_store.list_sessions() == []


def test_record_session_updates_existing(tmp_path):
    """已有活跃会话时 _record_session 更新而非创建副本。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)
    store.add_session("thread-existing", "旧标题")
    store.set_active("thread-existing")

    app = DeepSearchApp()
    app.session_store = store
    app.client = _make_mock_client(thread_id="thread-existing")

    app._record_session("新消息")

    assert app.session_store.get_active() == "thread-existing"
    sessions = app.session_store.list_sessions()
    assert len(sessions) == 1


async def test_action_new_session_clears_active(tmp_path):
    """action_new_session 清除 SessionStore 的活跃会话标记。"""
    store_path = tmp_path / "sessions.json"
    store = SessionStore.load(store_path)
    store.add_session("thread-old", "旧对话")
    store.set_active("thread-old")

    app = DeepSearchApp()
    app.session_store = store
    app.client = _make_mock_client(thread_id="thread-old")

    async with app.run_test() as pilot:
        await pilot.pause()
        await asyncio.sleep(0.2)

        app.action_new_session()
        await pilot.pause()

        # 活跃会话被清除
        assert app.session_store.get_active() is None
