"""ChatOpenAI subclass that preserves third-party ``reasoning_content``.

Vanilla ``ChatOpenAI`` targets the official OpenAI API spec and drops
non-standard fields like ``reasoning_content`` from third-party
OpenAI-compatible providers (GLM, DeepSeek, etc.).  This subclass
injects those fields into ``additional_kwargs`` so LangChain's standard
content-block pipeline can extract them as ``{"type": "reasoning",
"reasoning": "..."}`` blocks.

Streaming and non-streaming paths are both handled.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator, Iterator
from contextvars import ContextVar
from typing import Any

import openai
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessageChunk
from langchain_core.messages.base import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import (
    _astream_with_chunk_timeout,
    _handle_openai_api_error,
    _handle_openai_bad_request,
)
from pydantic import Field
from structlog.stdlib import get_logger

logger = get_logger(__name__)

_thinking_emitter_var: ContextVar[Any | None] = ContextVar("_thinking_emitter_var", default=None)


def set_thinking_emitter(emitter: Any | None):
    """注册当前 run 的 thinking emitter。

    这里必须使用 ContextVar，而不是把 emitter 绑到模型实例字段上：
    - SharedContext 会缓存并复用模型实例
    - 直接改实例字段会让并发 run 串线
    """

    return _thinking_emitter_var.set(emitter)


def reset_thinking_emitter(token) -> None:
    """恢复上一个 thinking emitter，上层 middleware 退出时必须调用。"""

    _thinking_emitter_var.reset(token)


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that preserves third-party ``reasoning_content``.

    Overrides the chunk conversion (streaming) and chat result creation
    (non-streaming) to copy ``reasoning_content`` from the raw provider
    response into ``additional_kwargs``.  From there, LangChain's
    standard ``AIMessage.content_blocks`` property extracts it as a
    typed ``reasoning`` content block.

    Usage::

        model = ReasoningChatOpenAI(
            model="glm-5.1-think-fast",
            base_url="https://fastai.enncloud.cn/v1",
            api_key="sk-...",
        )
    """

    # Detect whether the hidden flag to skip reasoning extraction is set.
    # When _reasoning_extraction_enabled is False, the subclass behaves
    # identically to vanilla ChatOpenAI — useful for models that don't
    # emit reasoning_content.
    _reasoning_extraction_enabled: bool = True
    # 原始输出日志默认关闭，由配置显式开启，避免在常规运行中打印大段模型内容。
    log_raw_output: bool = Field(default=False, exclude=True)
    # 日志长度统一截断，既保护日志体量，也避免一次回答把终端刷满。
    raw_output_max_chars: int = Field(default=4000, exclude=True)

    def _emit_thinking_reasoning_delta(self, text: str) -> None:
        """把 provider 暴露出的原始 reasoning 文本交给当前 run 的 emitter。"""

        emitter = _thinking_emitter_var.get()
        if not text:
            return
        if emitter is None:
            # 这里是“provider 明确给了 reasoning_content，但当前 run 没有安装 emitter”的硬证据。
            # 一旦打到这条日志，就不用再怀疑 SSE 过滤，而要回头查 middleware 是否真的包住了
            # 本次 model call，或是否存在跨线程/跨上下文丢失 ContextVar 的问题。
            logger.debug(
                "thinking_reasoning_delta_dropped",
                reason="emitter_missing",
                text_len=len(text),
                text_preview=text[:120],
            )
            return
        try:
            emitter({"text": text})
        except Exception:
            # thinking 是用户观察面，失败不能影响主回答链路。
            logger.warning("thinking_reasoning_emit_failed")

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        """Streaming path: inject ``reasoning_content`` into the chunk.

        Called for each SSE delta in Chat Completions streaming mode.
        Builds the standard ChatGenerationChunk via the parent, then
        patches ``additional_kwargs`` with the raw ``reasoning_content``
        from the delta (if present).

        Also removes ``model_provider`` from ``response_metadata`` so
        that ``AIMessageChunk.content_blocks`` skips the OpenAI
        translator path and falls through to the best-effort reasoning
        extraction from ``additional_kwargs``.
        """
        gen_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen_chunk is None:
            return None

        # Extract reasoning_content from the raw SSE delta.
        delta = self._get_delta_from_chunk(chunk)
        if delta is None:
            return gen_chunk

        if self._reasoning_extraction_enabled:
            reasoning = delta.get("reasoning_content")
            if reasoning and isinstance(gen_chunk.message, AIMessageChunk):
                gen_chunk.message.additional_kwargs["reasoning_content"] = reasoning
                # Remove model_provider so content_blocks skips the OpenAI
                # translator and falls through to the fallback path that
                # extracts reasoning from additional_kwargs.
                gen_chunk.message.response_metadata.pop("model_provider", None)
                # 这里直接复用 provider 原始 delta 文本，不做后端润色，保持 raw_text 目标。
                self._emit_thinking_reasoning_delta(str(reasoning))

        return gen_chunk

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """出站请求时保留 assistant `reasoning_content`，兼容 thinking 多轮协议。

        这里在父类 payload 基础上做最小补丁：
        - thinking 开关继续沿用工厂注入的 `extra_body` 下发；
        - 仅补上父类默认不会回传的 assistant `reasoning_content` 字段；
        - 这样既不破坏 LangChain 现有消息序列化逻辑，也满足 provider 对多轮
          thinking/tool-call 的协议要求。
        """

        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        payload_messages = payload.get("messages")
        if not isinstance(payload_messages, list):
            return payload

        messages = self._convert_input(input_).to_messages()
        for message, message_dict in zip(messages, payload_messages):
            if not isinstance(message, AIMessage) or not isinstance(message_dict, dict):
                continue
            reasoning = message.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                message_dict["reasoning_content"] = reasoning
        return payload

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """同步流式路径：缓存整个原始响应，再整体打印一条日志。

        这里复写父类实现的原因不是改 LangChain 语义，而是为了拿到 provider 原始 chunk，
        在一次完整响应结束后统一汇总打印，避免按 token/chunk 刷屏。
        """
        self._ensure_sync_client_available()
        kwargs["stream"] = True
        stream_usage = self._should_stream_usage(stream_usage, **kwargs)
        if stream_usage:
            kwargs["stream_options"] = {"include_usage": stream_usage}
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        default_chunk_class: type[BaseMessageChunk] = AIMessageChunk
        base_generation_info = {}
        raw_chunks: list[dict[str, Any]] = []
        response_id: str | None = None
        final_finish_reason: str | None = None

        try:
            if "response_format" in payload:
                if self.include_response_headers:
                    warnings.warn(
                        "Cannot currently include response headers when "
                        "response_format is specified."
                    )
                # 某些测试/兼容路径下 payload 可能还没显式带上 stream；这里容错处理，
                # 保持和父类语义一致，但不把缺失键放大成无关异常。
                payload.pop("stream", None)
                response_stream = self.root_client.beta.chat.completions.stream(
                    **payload
                )
                context_manager = response_stream
            else:
                if self.include_response_headers:
                    raw_response = self.client.with_raw_response.create(**payload)
                    response = raw_response.parse()
                    base_generation_info = {"headers": dict(raw_response.headers)}
                else:
                    response = self.client.create(**payload)
                context_manager = response
            with context_manager as response:
                is_first_chunk = True
                for chunk in response:
                    if not isinstance(chunk, dict):
                        chunk = chunk.model_dump()
                    response_id = response_id or chunk.get("id")
                    finish_reason = (chunk.get("choices") or [{}])[0].get("finish_reason")
                    if finish_reason is not None:
                        final_finish_reason = finish_reason
                    self._append_stream_delta(raw_chunks, chunk)
                    generation_chunk = self._convert_chunk_to_generation_chunk(
                        chunk,
                        default_chunk_class,
                        base_generation_info if is_first_chunk else {},
                    )
                    if generation_chunk is None:
                        continue
                    default_chunk_class = generation_chunk.message.__class__
                    logprobs = (generation_chunk.generation_info or {}).get("logprobs")
                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                            logprobs=logprobs,
                        )
                    is_first_chunk = False
                    yield generation_chunk
        except openai.BadRequestError as e:
            _handle_openai_bad_request(e)
        except openai.APIError as e:
            _handle_openai_api_error(e)
        finally:
            # 无论正常结束还是异常退出，都尽量把已收到的原始流式内容打印出来，
            # 便于定位“生成到一半断掉”这类问题。
            self._log_stream_response(
                raw_chunks,
                response_id=response_id,
                finish_reason=final_finish_reason,
            )

        if hasattr(response, "get_final_completion") and "response_format" in payload:
            final_completion = response.get_final_completion()
            generation_chunk = self._get_generation_chunk_from_completion(
                final_completion
            )
            if run_manager:
                run_manager.on_llm_new_token(
                    generation_chunk.text, chunk=generation_chunk
                )
            yield generation_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """异步流式路径：缓存整个原始响应，再整体打印一条日志。

        这里沿用父类的请求/回调逻辑，只增加局部缓冲，避免每个 chunk 一条日志。
        """
        kwargs["stream"] = True
        stream_usage = self._should_stream_usage(stream_usage, **kwargs)
        if stream_usage:
            kwargs["stream_options"] = {"include_usage": stream_usage}
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        default_chunk_class: type[BaseMessageChunk] = AIMessageChunk
        base_generation_info = {}
        raw_chunks: list[dict[str, Any]] = []
        response_id: str | None = None
        final_finish_reason: str | None = None

        try:
            if "response_format" in payload:
                if self.include_response_headers:
                    warnings.warn(
                        "Cannot currently include response headers when "
                        "response_format is specified."
                    )
                # 与同步路径相同：允许 payload 在测试或特殊兼容场景下缺少 stream 字段。
                payload.pop("stream", None)
                response_stream = self.root_async_client.beta.chat.completions.stream(
                    **payload
                )
                context_manager = response_stream
            else:
                if self.include_response_headers:
                    raw_response = await self.async_client.with_raw_response.create(
                        **payload
                    )
                    response = raw_response.parse()
                    base_generation_info = {"headers": dict(raw_response.headers)}
                else:
                    response = await self.async_client.create(**payload)
                context_manager = response
            async with context_manager as response:
                is_first_chunk = True
                async for chunk in _astream_with_chunk_timeout(
                    response,
                    self.stream_chunk_timeout,
                    model_name=self.model_name,
                ):
                    if not isinstance(chunk, dict):
                        chunk = chunk.model_dump()
                    response_id = response_id or chunk.get("id")
                    finish_reason = (chunk.get("choices") or [{}])[0].get("finish_reason")
                    if finish_reason is not None:
                        final_finish_reason = finish_reason
                    self._append_stream_delta(raw_chunks, chunk)
                    generation_chunk = self._convert_chunk_to_generation_chunk(
                        chunk,
                        default_chunk_class,
                        base_generation_info if is_first_chunk else {},
                    )
                    if generation_chunk is None:
                        continue
                    default_chunk_class = generation_chunk.message.__class__
                    logprobs = (generation_chunk.generation_info or {}).get("logprobs")
                    if run_manager:
                        await run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                            logprobs=logprobs,
                        )
                    is_first_chunk = False
                    yield generation_chunk
        except openai.BadRequestError as e:
            _handle_openai_bad_request(e)
        except openai.APIError as e:
            _handle_openai_api_error(e)
        finally:
            # 和同步流一样，哪怕流中途失败，也保留已收到的原始内容用于排障。
            self._log_stream_response(
                raw_chunks,
                response_id=response_id,
                finish_reason=final_finish_reason,
            )

        if hasattr(response, "get_final_completion") and "response_format" in payload:
            final_completion = await response.get_final_completion()
            generation_chunk = self._get_generation_chunk_from_completion(
                final_completion
            )
            if run_manager:
                await run_manager.on_llm_new_token(
                    generation_chunk.text, chunk=generation_chunk
                )
            yield generation_chunk

    def _create_chat_result(
        self,
        response: dict | Any,
        generation_info: dict | None = None,
    ) -> ChatResult:
        """Non-streaming path: inject ``reasoning_content`` into the message.

        Called after a complete Chat Completions response.  Builds the
        standard ChatResult via the parent, then patches
        ``additional_kwargs`` on each AIMessage with the raw
        ``reasoning_content`` from the response (if present).

        Also removes ``model_provider`` from ``response_metadata`` so
        that ``AIMessage.content_blocks`` uses the fallback reasoning
        extraction path.
        """
        result = super()._create_chat_result(response, generation_info)

        response_dict = response if isinstance(response, dict) else {}
        choices = response_dict.get("choices", [])

        if self._reasoning_extraction_enabled:
            for gen, choice in zip(result.generations, choices):
                msg = choice.get("message", {})
                reasoning = msg.get("reasoning_content")
                if reasoning and isinstance(gen.message, AIMessage):
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
                    gen.message.response_metadata.pop("model_provider", None)
                    # 非流式 provider 至少把最终 reasoning 文本补打一份，保持前端可见性一致。
                    self._emit_thinking_reasoning_delta(str(reasoning))

        # 非流式场景下，这里拿到完整 provider 响应，记录第一条 message 原文最直观。
        self._log_non_stream_response(response_dict)
        return result

    @staticmethod
    def _get_delta_from_chunk(chunk: dict) -> dict | None:
        """Extract the delta dict from a streaming chunk.

        The Chat Completions SSE format is::

            {"choices": [{"delta": {"reasoning_content": "...", ...}, ...}], ...}

        Returns the first ``delta`` dict, or None.
        """
        choices = chunk.get("choices", [])
        if not choices:
            return None
        return choices[0].get("delta")

    def _log_non_stream_response(self, response_dict: dict[str, Any]) -> None:
        """记录非流式原始输出。

        这里直接读取 provider 返回的第一条 choice.message，优先保留最接近原始协议
        的内容，而不是依赖 LangChain 二次转换后的 AIMessage。为了提高可读性，
        同时把常见字段整理成单独日志键，避免排障时先手动拆 JSON。
        """
        if not self.log_raw_output:
            return

        choices = response_dict.get("choices", [])
        if not choices:
            return

        message = choices[0].get("message", {})
        summary = self._summarize_message_payload(message)
        logger.info(
            "LLM raw output",
            model=self.model_name,
            stream=False,
            role=summary["role"],
            content_text=self._truncate_text(summary["content_text"]),
            reasoning_text=self._truncate_text(summary["reasoning_text"]),
            tool_calls_json=self._truncate_text(self._dump_json(summary["tool_calls"])),
            function_call_json=self._truncate_text(self._dump_json(summary["function_call"])),
            # `raw_message` 不能省。
            # 前面这些拆好的字段适合日常观察，但一旦 provider 协议字段有漂移，
            # 仍然需要保留最接近原始返回的 JSON 片段作为铁证，否则测试只能证明
            # “摘要字段存在”，却无法证明底层真实响应长什么样。
            raw_message=self._truncate_text(self._dump_json(message)),
            finish_reason=choices[0].get("finish_reason"),
            response_id=response_dict.get("id"),
        )

    def _append_stream_delta(
        self,
        raw_chunks: list[dict[str, Any]],
        chunk: dict[str, Any],
    ) -> None:
        """只缓存有实际 delta 的 chunk，避免 usage/空壳事件污染最终日志。"""
        if not self.log_raw_output:
            return

        delta = self._get_delta_from_chunk(chunk)
        if delta:
            # 这里保留原始 delta 结构，后续统一 JSON 化，方便观察 role/content/tool_calls 等字段。
            raw_chunks.append(delta)

    def _log_stream_response(
        self,
        raw_chunks: list[dict[str, Any]],
        *,
        response_id: str | None,
        finish_reason: str | None,
    ) -> None:
        """记录一次完整流式响应的原始输出。

        这里既保留完整 delta 序列，也额外整理出最终 content/reasoning/tool_calls。
        这样日常看日志时先看整理后的字段，真要追底层协议时再看 raw_message。
        """
        if not self.log_raw_output or not raw_chunks:
            return

        summary = self._summarize_stream_deltas(raw_chunks)
        logger.info(
            "LLM raw stream output",
            model=self.model_name,
            stream=True,
            role=summary["role"],
            content_text=self._truncate_text(summary["content_text"]),
            reasoning_text=self._truncate_text(summary["reasoning_text"]),
            tool_calls_json=self._truncate_text(self._dump_json(summary["tool_calls"])),
            function_call_json=self._truncate_text(self._dump_json(summary["function_call"])),
            # 流式场景更需要保留完整 delta 序列：
            # - 上层看到的最终 content 只是聚合结果；
            # - 真正排查 tool_calls / reasoning_content 跨 chunk 拼接问题时，
            #   必须能回放原始 delta 序列。
            raw_message=self._truncate_text(self._dump_json(raw_chunks)),
            response_id=response_id,
            finish_reason=finish_reason,
            chunk_count=len(raw_chunks),
        )

    def _summarize_message_payload(self, message: dict[str, Any]) -> dict[str, Any]:
        """把非流式 provider message 拆成更直观的日志字段。"""
        return {
            "role": message.get("role"),
            # 非流式 content 可能是字符串或 block 列表；这里统一转成可读文本。
            "content_text": self._coerce_text(message.get("content")),
            "reasoning_text": self._coerce_text(message.get("reasoning_content")),
            # 保留原始 tool_calls 结构，避免在日志层擅自丢字段。
            "tool_calls": message.get("tool_calls") or [],
            "function_call": message.get("function_call") or {},
        }

    def _summarize_stream_deltas(self, raw_chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """把流式 delta 序列整理成最终可读摘要。

        OpenAI 兼容流里，content/reasoning/tool_calls 经常跨多个 chunk 逐步补全。
        这里做最小必要聚合：
        - content / reasoning_content 直接按顺序拼接；
        - tool_calls 按 index 聚合，持续拼接 function.arguments；
        - function_call 兼容旧字段，按相同方式拼接。
        """
        role: str | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        function_call: dict[str, str] = {}
        tool_calls: dict[int, dict[str, Any]] = {}

        for delta in raw_chunks:
            if role is None and delta.get("role"):
                role = str(delta.get("role"))

            content_text = self._coerce_text(delta.get("content"))
            if content_text:
                content_parts.append(content_text)

            reasoning_text = self._coerce_text(delta.get("reasoning_content"))
            if reasoning_text:
                reasoning_parts.append(reasoning_text)

            raw_function_call = delta.get("function_call") or {}
            if raw_function_call:
                # 旧式 function_call 增量一般分 name / arguments 多次返回，这里持续拼接。
                function_call["name"] = function_call.get("name", "") + self._coerce_text(
                    raw_function_call.get("name")
                )
                function_call["arguments"] = function_call.get("arguments", "") + self._coerce_text(
                    raw_function_call.get("arguments")
                )

            for raw_tool_call in delta.get("tool_calls") or []:
                index = int(raw_tool_call.get("index", 0))
                tool_call = tool_calls.setdefault(
                    index,
                    {
                        "index": index,
                        "id": raw_tool_call.get("id"),
                        "type": raw_tool_call.get("type"),
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if raw_tool_call.get("id"):
                    tool_call["id"] = raw_tool_call.get("id")
                if raw_tool_call.get("type"):
                    tool_call["type"] = raw_tool_call.get("type")
                function_payload = raw_tool_call.get("function") or {}
                # tool_call 的函数名和参数经常被分片返回，日志里需要看到最终拼起来的结果。
                tool_call["function"]["name"] += self._coerce_text(function_payload.get("name"))
                tool_call["function"]["arguments"] += self._coerce_text(
                    function_payload.get("arguments")
                )

        return {
            "role": role,
            "content_text": "".join(content_parts),
            "reasoning_text": "".join(reasoning_parts),
            "tool_calls": [tool_calls[idx] for idx in sorted(tool_calls)],
            "function_call": function_call,
        }

    def _truncate_text(self, text: str) -> str:
        """统一截断日志文本，避免过长输出冲垮日志可读性。"""
        if self.raw_output_max_chars <= 0 or len(text) <= self.raw_output_max_chars:
            return text
        return f"{text[: self.raw_output_max_chars]}...<truncated>"

    @staticmethod
    def _dump_json(payload: Any) -> str:
        """把原始 provider 片段稳定转成 JSON 字符串，日志更容易 grep。"""
        return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))

    @staticmethod
    def _coerce_text(value: Any) -> str:
        """把 provider 字段尽量转成可读文本，供日志摘要复用。"""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    # content block 里最常见的是 `text`，其余结构退化成紧凑 JSON。
                    parts.append(str(item.get("text", ReasoningChatOpenAI._dump_json(item))))
                else:
                    parts.append(str(item))
            return "".join(parts)
        if isinstance(value, dict):
            return ReasoningChatOpenAI._dump_json(value)
        return str(value)
