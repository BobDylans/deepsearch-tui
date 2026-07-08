from __future__ import annotations

"""对话记忆摘要服务。

滑动窗口策略：
- 最近 window_size 条消息直接格式化为文本
- 更早的消息用 LLM 摘要压缩
- 摘要缓存在 state.conversation_summary，窗口未滑动时复用
"""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from structlog.stdlib import get_logger

from deepsearch.config import AppSettings

logger = get_logger(__name__)

_SUMMARY_PROMPT = """请将以下对话历史压缩为简洁的摘要，保留关键信息（用户意图、已确定的事实、重要决策、未解决的问题）。不要包含闲聊内容。

对话历史:
{conversation_text}

摘要（不超过 {max_tokens} 字）:"""


class ConversationSummarizer:
    """滑动窗口 + LLM 摘要压缩。"""

    def __init__(self, settings: AppSettings):
        self._settings = settings
        self._model: Any = None  # 延迟创建

    def _get_model(self):
        """延迟创建 LLM 模型。"""
        if self._model is None:
            from deepsearch.llm import create_tagging_model

            self._model = create_tagging_model(self._settings)
        return self._model

    def _format_message(self, msg: BaseMessage) -> str:
        """格式化单条消息为文本。"""
        content = getattr(msg, "content", "") or ""
        if isinstance(content, list):
            content = str(content)
        msg_type = getattr(msg, "type", "")

        if isinstance(msg, HumanMessage) or msg_type in ("human", "user"):
            return f"用户: {content}"
        elif isinstance(msg, AIMessage) or msg_type in ("ai", "assistant"):
            return f"AI: {content}"
        elif isinstance(msg, ToolMessage) or msg_type == "tool":
            name = getattr(msg, "name", "tool")
            return f"工具[{name}]: {content}"
        else:
            return f"{msg_type}: {content}"

    def _format_messages(self, messages: list[BaseMessage]) -> str:
        """格式化消息列表为文本。"""
        return "\n".join(self._format_message(m) for m in messages)

    async def _summarize(self, messages: list[BaseMessage]) -> str:
        """用 LLM 摘要消息列表。"""
        conversation_text = self._format_messages(messages)
        prompt = _SUMMARY_PROMPT.format(
            conversation_text=conversation_text,
            max_tokens=self._settings.memory.summary_max_tokens,
        )

        try:
            model = self._get_model()
            response = await model.ainvoke([HumanMessage(content=prompt)])
            summary = getattr(response, "content", "") or ""
            if isinstance(summary, list):
                summary = str(summary)
            logger.info(
                "memory_summary_generated",
                input_count=len(messages),
                summary_len=len(summary),
            )
            return summary.strip()
        except Exception as e:
            logger.warning("memory_summary_failed", error=str(e))
            return ""

    async def build_memory_text(
        self,
        messages: list[BaseMessage],
        cached_summary: str = "",
    ) -> tuple[str, str]:
        """构建对话记忆文本。

        Returns:
            (memory_text, new_summary)
            - memory_text: 注入 prompt 的对话历史文本
            - new_summary: 更新后的摘要缓存（未变化时等于 cached_summary）
        """
        # 过滤掉空消息
        msgs = [m for m in messages if getattr(m, "content", "")]

        window = self._settings.memory.window_size
        threshold = self._settings.memory.summary_threshold

        # 短对话：全量保留
        if len(msgs) <= threshold:
            memory_text = self._format_messages(msgs)
            return memory_text, ""

        # 长对话：滑动窗口
        old_messages = msgs[:-window] if window > 0 else []
        recent_messages = msgs[-window:] if window > 0 else msgs

        # 缓存策略：cached_summary 非空时复用，避免重复调 LLM
        if cached_summary:
            summary = cached_summary
        else:
            summary = await self._summarize(old_messages)

        # 构建记忆文本
        parts = []
        if summary:
            parts.append(f"### 历史摘要\n{summary}")
        if recent_messages:
            parts.append(
                f"### 近期对话\n{self._format_messages(recent_messages)}"
            )

        memory_text = "\n\n".join(parts)
        return memory_text, summary
