from __future__ import annotations

"""emit_thinking_event 测试。"""

from deepsearch.middleware.thinking_trace.thinking_events import emit_thinking_event
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def test_emit_with_explicit_writer():
    """显式 writer 时，事件被写入。"""
    captured = []
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)

    result = emit_thinking_event(
        "thinking.phase_started",
        payload={"phase_id": "understanding_query", "status": "active"},
        writer=lambda event: captured.append(event),
        subject=identity,
        tags=["deepsearch_main"],
        business={"scene": "deepsearch"},
    )

    assert result is True
    assert len(captured) == 1
    event = captured[0]
    assert event["type"] == "thinking"
    assert event["schema_version"] == "thinking_event/v1"
    assert event["event_name"] == "thinking.phase_started"
    assert event["payload"]["phase_id"] == "understanding_query"
    assert event["subject"]["agent_name"] == "deepsearch_main"
    assert event["tags"] == ["deepsearch_main"]


def test_emit_no_writer_returns_false():
    """无 writer 时返回 False，不抛错。"""
    result = emit_thinking_event(
        "thinking.completed",
        payload={},
        writer=None,
    )
    assert result is False


def test_emit_subject_overrides():
    """subject_overrides 覆写 component 字段。"""
    captured = []
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)

    emit_thinking_event(
        "thinking.entry_added",
        payload={"entry": {"text": "test"}},
        writer=lambda e: captured.append(e),
        subject=identity,
        subject_overrides={"component_type": "tool", "component_name": "vector_search"},
    )

    event = captured[0]
    assert event["subject"]["component_type"] == "tool"
    assert event["subject"]["component_name"] == "vector_search"
    assert event["subject"]["agent_name"] == "deepsearch_main"