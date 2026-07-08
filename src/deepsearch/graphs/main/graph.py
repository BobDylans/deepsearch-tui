from __future__ import annotations

"""DeepSearch 主对话图。

Phase 2 版：START → main_agent → END
- main_agent 节点调用 create_agent 产物
- Phase 3 会加 context_loader 子图（检索预取）和 graph_entry/graph_exit

关键设计（复用 family-agent 模式）：
- main_node 返回 dict(result) 完整透传，不截断
- agent.ainvoke 传 subgraphs=True，让 custom events 能冒泡
"""

from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from structlog.stdlib import get_logger

from deepsearch.agents.main import build_conversation_agent
from deepsearch.config import AppSettings, load_settings
from deepsearch.runtime.stream_writer import set_root_stream_writer, reset_root_stream_writer
from deepsearch.graphs.main.nodes.context_loader import context_loader_node
from deepsearch.utils.state import DeepSearchState, DeepSearchStateSchema

logger = get_logger(__name__)


def build_deepsearch_graph(settings: AppSettings | None = None):
    """组装 DeepSearch 主图。

    Phase 2: START → main → END
    Phase 3 将扩展为: START → graph_entry → context_loader → main → graph_exit → END

    Args:
        settings: 应用配置。None 时自动加载。

    Returns:
        CompiledStateGraph graph 实例
    """
    if settings is None:
        settings = load_settings()

    agent = build_conversation_agent(settings)

    async def main_node(
        state: DeepSearchState,
        config: Optional[RunnableConfig] = None,
    ) -> dict[str, Any]:
        """执行主对话 agent。

        把 create_agent 产物包成 graph node：
        - graph 负责编排和数据流转
        - agent 负责模型对话和工具调用循环
        """
        logger.info(
            "deepsearch_main_node_start",
            message_count=len(state.get("messages", [])),
            has_rag_context=bool(state.get("rag_context_text")),
        )

        # 设置 root stream writer，让 middleware 的 custom 事件能冒泡到 SSE
        writer_token = None
        if config and "configurable" in config:
            try:
                from langgraph.config import get_stream_writer

                root_writer = get_stream_writer()
                if root_writer is not None:
                    writer_token = set_root_stream_writer(root_writer)
            except Exception:
                pass

        try:
            # subgraphs=True 让 custom events（thinking trace 等）能冒泡到 SSE 流
            result = await agent.ainvoke(state, config=config, subgraphs=True)
        except Exception as e:
            logger.error("deepsearch_main_node_error", error=str(e), exc_info=True)
            # 降级：返回错误消息，不让 graph 崩溃
            from langchain_core.messages import AIMessage
            return {
                "messages": [
                    AIMessage(content=f"抱歉，处理时出现错误: {e}")
                ]
            }
        finally:
            if writer_token is not None:
                reset_root_stream_writer(writer_token)

        # 完整透传 agent 结果，不截断
        # 原因：agent 内部可能写了 ui / rag_documents 等运行时字段，
        # 如果这里只回传 messages，线程最终 state 会和 agent 协议脱节。
        result_dict = dict(result)

        logger.info(
            "deepsearch_main_node_done",
            result_keys=sorted(result_dict.keys()),
            message_count=len(result_dict.get("messages", [])),
        )

        return result_dict

    builder = StateGraph(DeepSearchStateSchema)

    builder.add_node("context_loader", context_loader_node)  # type: ignore[call-arg]
    builder.add_node("main", main_node)  # type: ignore[call-arg]

    builder.add_edge(START, "context_loader")
    builder.add_edge("context_loader", "main")
    builder.add_edge("main", END)

    return builder.compile()
