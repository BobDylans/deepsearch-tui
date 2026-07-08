"""custom_event_envelope builder 测试。"""

from deepsearch.utils.custom_event_envelope import build_custom_event_envelope


def test_envelope_basic_fields():
    """envelope 包含所有固定字段。"""
    event = build_custom_event_envelope(
        event_type="thinking",
        schema_version="thinking_event/v1",
        event_name="thinking.phase_started",
        context={"thread_id": "t1", "run_id": "r1"},
        subject={"agent_name": "deepsearch_main", "agent_role": "main"},
        business={"scene": "deepsearch"},
        payload={"phase_id": "understanding_query", "status": "active"},
    )
    assert event["type"] == "thinking"
    assert event["schema_version"] == "thinking_event/v1"
    assert event["event_name"] == "thinking.phase_started"
    assert event["emitted_at"]  # ISO 字符串
    assert event["tags"] == []
    assert event["context"]["thread_id"] == "t1"
    assert event["subject"]["agent_name"] == "deepsearch_main"
    assert event["business"]["scene"] == "deepsearch"
    assert event["payload"]["phase_id"] == "understanding_query"


def test_envelope_tags():
    """tags 列表正确传递。"""
    event = build_custom_event_envelope(
        event_type="thinking",
        schema_version="thinking_event/v1",
        event_name="thinking.chunk",
        context=None,
        subject=None,
        business=None,
        payload={"text": "hello"},
        tags=["deepsearch_main"],
    )
    assert event["tags"] == ["deepsearch_main"]


def test_envelope_none_mapping_become_empty_dict():
    """None mapping 转为空 dict，不抛错。"""
    event = build_custom_event_envelope(
        event_type="telemetry",
        schema_version="telemetry_event/v1",
        event_name="model.before",
        context=None,
        subject=None,
        business=None,
        payload=None,
    )
    assert event["context"] == {}
    assert event["subject"] == {}
    assert event["business"] == {}
    assert event["payload"] == {}


def test_envelope_dict_isolation():
    """传入的 dict 被复制，后续修改不影响 envelope。"""
    ctx = {"thread_id": "t1"}
    event = build_custom_event_envelope(
        event_type="thinking",
        schema_version="thinking_event/v1",
        event_name="test",
        context=ctx,
        subject={},
        business={},
        payload={},
    )
    ctx["thread_id"] = "modified"
    assert event["context"]["thread_id"] == "t1"  # 不受影响