from __future__ import annotations

"""deepsearch thinking 阶段枚举和常量。

替代 family-agent 的 INTENT/NEED_SPECIALIST/SUPPLY_SPECIALIST/RESULT，
适配深度检索场景的 5 阶段。
"""

from enum import StrEnum


class ThinkingPhaseId(StrEnum):
    """deepsearch 检索思维 5 阶段。"""

    UNDERSTANDING_QUERY = "understanding_query"
    RETRIEVING = "retrieving"
    ANALYZING = "analyzing"
    SYNTHESIZING = "synthesizing"
    RESPONDING = "responding"


class ThinkingStepStatus(StrEnum):
    """单步骤状态。"""

    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


class ThinkingRunStatus(StrEnum):
    """整轮 thinking 运行状态。"""

    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


# 阶段中文标题
PHASE_TITLES: dict[str, str] = {
    ThinkingPhaseId.UNDERSTANDING_QUERY.value: "正在理解你的查询",
    ThinkingPhaseId.RETRIEVING.value: "正在检索文档",
    ThinkingPhaseId.ANALYZING.value: "正在分析检索结果",
    ThinkingPhaseId.SYNTHESIZING.value: "正在综合多来源信息",
    ThinkingPhaseId.RESPONDING.value: "正在生成回答",
}

# 工具名 → 阶段映射
TOOL_PHASE_MAP: dict[str, str] = {
    "vector_search": ThinkingPhaseId.RETRIEVING.value,
    "fulltext_search": ThinkingPhaseId.RETRIEVING.value,
    "read_document": ThinkingPhaseId.ANALYZING.value,
    "list_collections": ThinkingPhaseId.UNDERSTANDING_QUERY.value,
}