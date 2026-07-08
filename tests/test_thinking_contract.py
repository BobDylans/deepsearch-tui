"""thinking_contract 阶段枚举测试。"""

from deepsearch.middleware.thinking_trace.thinking_contract import (
    PHASE_TITLES,
    ThinkingPhaseId,
    ThinkingRunStatus,
    ThinkingStepStatus,
    TOOL_PHASE_MAP,
)


def test_phase_ids():
    """5 个阶段 ID 正确。"""
    assert ThinkingPhaseId.UNDERSTANDING_QUERY == "understanding_query"
    assert ThinkingPhaseId.RETRIEVING == "retrieving"
    assert ThinkingPhaseId.ANALYZING == "analyzing"
    assert ThinkingPhaseId.SYNTHESIZING == "synthesizing"
    assert ThinkingPhaseId.RESPONDING == "responding"


def test_step_statuses():
    assert ThinkingStepStatus.PENDING == "pending"
    assert ThinkingStepStatus.ACTIVE == "active"
    assert ThinkingStepStatus.COMPLETED == "completed"


def test_run_statuses():
    assert ThinkingRunStatus.ACTIVE == "active"
    assert ThinkingRunStatus.COMPLETED == "completed"


def test_phase_titles_cover_all_phases():
    """每个阶段都有中文标题。"""
    for phase in ThinkingPhaseId:
        assert phase.value in PHASE_TITLES
        assert PHASE_TITLES[phase.value]  # 非空


def test_phase_titles_content():
    assert PHASE_TITLES["understanding_query"] == "正在理解你的查询"
    assert PHASE_TITLES["retrieving"] == "正在检索文档"
    assert PHASE_TITLES["analyzing"] == "正在分析检索结果"
    assert PHASE_TITLES["synthesizing"] == "正在综合多来源信息"
    assert PHASE_TITLES["responding"] == "正在生成回答"


def test_tool_phase_map():
    """工具名到阶段的映射正确。"""
    assert TOOL_PHASE_MAP["vector_search"] == "retrieving"
    assert TOOL_PHASE_MAP["fulltext_search"] == "retrieving"
    assert TOOL_PHASE_MAP["read_document"] == "analyzing"
    assert TOOL_PHASE_MAP["list_collections"] == "understanding_query"