from __future__ import annotations

"""DeepSearch 主对话图。

Phase 1 占位版：只包含 START → main_agent → END 的最小拓扑。
后续 Phase 逐步加：
- Phase 2: context_loader 子图（检索预取）
- Phase 3: graph_entry / graph_exit 边界节点
- Phase 5: enqueue_memory_job 后台任务投递
"""

from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from structlog.stdlib import get_logger

from deepsearch.utils.state import DeepSearchState, DeepSearchStateSchema

logger = get_logger(__name__)


async def placeholder_main_node(
    state: DeepSearchState,
    config: Optional[RunnableConfig] = None,
) -> dict[str, Any]:
    """Phase 1 占位节点：返回固定欢迎消息。

    Phase 2 会替换为真正的 create_agent 调用。
    """
    from langchain_core.messages import AIMessage

    logger.info("deepsearch_placeholder_main_node", message_count=len(state.get("messages", [])))

    return {
        "messages": [
            AIMessage(
                content=(
                    "你好！我是 DeepSearch 深度检索助手。\n\n"
                    "当前是 Phase 1 骨架阶段，检索引擎尚未接入。\n"
                    "Phase 2 将接入 ChromaDB 向量检索 + 全文检索工具链。"
                )
            )
        ]
    }


def build_deepsearch_graph():
    """组装 DeepSearch 主图。

    Phase 1: START → main → END（占位）
    """
    builder = StateGraph(DeepSearchStateSchema)

    builder.add_node("main", placeholder_main_node)  # type: ignore[call-arg]

    builder.add_edge(START, "main")
    builder.add_edge("main", END)

    return builder.compile()
