from __future__ import annotations

"""LLM 工厂。

这个模块的职责是把配置对象转换成真正可调用的模型实例。
目前只支持 OpenAI 兼容接口，但通过保留 `provider` 字段，
后续可以继续扩展到更多模型供应商。
"""

from typing import Any

import httpx

from deepsearch.llm.reasoning_model import ReasoningChatOpenAI
from deepsearch.config import AppSettings
from deepsearch.config.settings import (
    AgentModelOverrideSettings,
    ModelSettings,
)

# 是否启用内核级 TCP keepalive（SO_KEEPALIVE + TCP_KEEPIDLE/INTVL/KEEPCNT）。
# 默认启用：LLM 流式响应是长连接，keepalive 能让内核主动探测死连接，
# 避免连接被中间 NAT/防火墙悄悄回收后，下次发数据才发现连接已死。
# 这个开关只控制“要不要给 socket 设 keepalive 选项”，不影响代理行为——
# 我们始终用 trust_env=False 的自建 transport，代理永远不会被读。
_ENABLE_TCP_KEEPALIVE = True


def _default_keepalive_socket_options() -> tuple[tuple[int, int, int], ...]:
    """复用 langchain-openai 自带的 keepalive socket 选项组合。

    不自己另起一套数值，直接用官方默认，保证和 langchain-openai 原本
    注入的 keepalive 行为一致（macOS 上是 SO_KEEPALIVE + TCP_KEEPALIVE/
    KEEPINTVL/KEEPCNT）。这样我们的自建 transport 等价于“官方注入的 transport
    + 额外的 trust_env=False”，行为差异只在不读代理这一点上。
    """

    try:
        from langchain_openai.chat_models._client_utils import (
            _default_socket_options,
        )
    except ImportError:
        # 极少数情况下 langchain-openai 重构了内部路径，降级为不带 keepalive，
        # 至少保证 trust_env=False 的代理禁用不丢。
        return ()
    return _default_socket_options()


def _build_httpx_clients(
    *,
    timeout: float,
    socket_options: tuple[tuple[int, int, int], ...] = (),
) -> tuple[httpx.Client, httpx.AsyncClient]:
    """构造统一的 LLM 底层 httpx client。

    核心约束（两条，缺一不可）：
    1. 始终 `trust_env=False`：禁止 httpx 读环境变量代理（HTTP_PROXY 等）和
       macOS/Windows 系统代理。LLM 端点是内网直连（fastai.enncloud.cn → 10.x），
       绝不能被本机 Clash/系统代理劫持，否则会 30s 超时。
    2. 当需要 keepalive 时，把 `socket_options` 应用到 transport 上，而不是
       依赖 langchain-openai 注入 transport——因为我们自己的 transport 同时
       携带 trust_env=False，keepalive 和禁代理可以并存。

    历史根因（必读，否则会重新踩坑）：
    - 早期我们只传 `httpx.AsyncClient(trust_env=False)` 给 ChatOpenAI，以为
      这样就禁掉代理了。但 langchain-openai 1.3.x 为了应用默认的 TCP keepalive
      socket 选项，会注入一个**自定义 httpx transport**，这个 transport 会
      **架空**我们传入的 client（包括 trust_env=False）。而 openai SDK 自己
      又用 urllib.request.getproxies() 读到了系统代理，结果开着 Clash 系统
      代理时请求被路由到 127.0.0.1:7897 → 30s ReadTimeout → specialist 卡 90s。
    - 修复方式：我们自己建一个 trust_env=False 的 transport，并把 keepalive
      socket options 直接传给 httpx transport（httpx 0.28+ 的
      AsyncHTTPTransport/HTTPTransport 原生支持 socket_options 参数），
      再把这个 transport 传给 ChatOpenAI。源码逻辑：传了 http_async_client →
      走“用户 fully control”路径，langchain 不再替换 transport，
      keepalive 和禁代理同时生效。
    - 已铁证验证：开着 Clash 系统代理时，specialist 不再超时，
      返回 401/200 而非 ReadTimeout。

    注意：
    - 这里只影响通过 `create_chat_model(...)` 出去的对话模型请求；
    - portrait / workshop / runtime 等其它 HTTP 调用链路不在这里顺手改。
    """

    if socket_options:
        # httpx 0.28.1：AsyncHTTPTransport/HTTPTransport 直接接受 socket_options
        # kwarg（已用 inspect.signature 确认）。把 keepalive 挂在 transport 上，
        # 同时 transport trust_env=False，代理检测在这层也被关死。
        sync_transport = httpx.HTTPTransport(
            retries=0, trust_env=False, socket_options=socket_options
        )
        async_transport = httpx.AsyncHTTPTransport(
            retries=0, trust_env=False, socket_options=socket_options
        )
        return (
            httpx.Client(timeout=timeout, trust_env=False, transport=sync_transport),
            httpx.AsyncClient(
                timeout=timeout, trust_env=False, transport=async_transport
            ),
        )

    # 无 socket_options：简单 trust_env=False client（兼容旧调用路径）。
    return (
        httpx.Client(timeout=timeout, trust_env=False),
        httpx.AsyncClient(timeout=timeout, trust_env=False),
    )


def create_chat_model(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    timeout: float,
    max_retries: int,
    extra_body: dict[str, Any] | None = None,
    log_raw_output: bool = False,
    raw_output_max_chars: int = 4000,
    http_socket_options: tuple[tuple[int, int, int], ...] = (),
):
    """根据标准化参数创建聊天模型实例。

    注：
    - 原始输出日志能力挂在模型层，这样主对话、子代理、标签抽取都能统一复用；
    - 是否开启以及最大截断长度由配置控制，避免代码里写死。

    强约束：
    - 当前仓库已经禁止在 e2e/story 验证链路里切脚本化 fake model；
    - 这里始终返回真实 reasoning model，避免测试/运行时再偷偷走本地假模型分支；
    - 若未来需要受控 fake，只能在单测里显式构造，不能再挂到全局模型工厂。

    代理与 keepalive（关键，详见 `_build_httpx_clients` 的根因注释）：
    - `http_socket_options` 非空时，自建带 keepalive + trust_env=False 的 transport
      传给 ChatOpenAI，绕开 langchain-openai 的 transport 注入，keepalive 与禁代理并存。
    - 默认空 tuple = 不带 keepalive，只 trust_env=False（仍能禁代理，但长连接保活能力弱）。
    - 上层 `create_main_model`/`create_agent_model`/`create_tagging_model` 默认会传
      `_default_keepalive_socket_options()`，统一启用 keepalive。
    """
    if provider != "openai":
        raise ValueError(f"暂不支持的 provider: {provider}")
    http_client, http_async_client = _build_httpx_clients(
        timeout=timeout, socket_options=http_socket_options
    )
    return ReasoningChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        http_client=http_client,
        http_async_client=http_async_client,
        # 显式传 http_socket_options 给模型层，让 langchain-openai 知道我们已自管理
        # keepalive（虽然 transport 已自带，但显式传可避免某些版本仍尝试注入默认 transport）。
        http_socket_options=http_socket_options,
        # 这里走 `extra_body`，是为了保持当前项目真实 `/chat/completions` 路径不变；
        # 若改用官方 `reasoning=`，langchain-openai 会自动切到 Responses API，
        # 与当前 provider/日志验证到的运行轨迹不一致。
        extra_body=extra_body or {},
        log_raw_output=log_raw_output,
        raw_output_max_chars=raw_output_max_chars,
    )


def create_main_model(settings: AppSettings):
    """创建主对话模型。"""
    cfg = settings.model
    return create_chat_model(
        provider=cfg.provider,
        model=cfg.model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
        extra_body=cfg.extra_body,
        log_raw_output=cfg.log_raw_output,
        raw_output_max_chars=cfg.raw_output_max_chars,
        # 默认启用内核级 TCP keepalive（详见 _build_httpx_clients 根因注释）。
        http_socket_options=_default_keepalive_socket_options() if _ENABLE_TCP_KEEPALIVE else (),
    )


def _resolve_agent_model_settings(
    settings: AppSettings,
    agent_name: str,
) -> ModelSettings:
    """解析某个 agent 的最终模型配置。

    规则非常简单：
    - 默认直接继承 `settings.model`
    - 若当前 agent 存在覆盖项，则只覆盖填写了值的字段

    这里返回完整 `ModelSettings`，避免下游 builder 再各自实现一套合并逻辑。
    """

    base_cfg = settings.model
    override_cfg = settings.agent_models.get(agent_name)
    if override_cfg is None:
        return base_cfg

    merged = {
        "provider": override_cfg.provider or base_cfg.provider,
        "model": override_cfg.model or base_cfg.model,
        "base_url": override_cfg.base_url or base_cfg.base_url,
        "api_key": override_cfg.api_key or base_cfg.api_key,
        "temperature": base_cfg.temperature if override_cfg.temperature is None else override_cfg.temperature,
        "timeout": base_cfg.timeout if override_cfg.timeout is None else override_cfg.timeout,
        "max_retries": base_cfg.max_retries if override_cfg.max_retries is None else override_cfg.max_retries,
        "extra_body": base_cfg.extra_body if override_cfg.extra_body is None else override_cfg.extra_body,
        "log_raw_output": base_cfg.log_raw_output if override_cfg.log_raw_output is None else override_cfg.log_raw_output,
        "raw_output_max_chars": (
            base_cfg.raw_output_max_chars
            if override_cfg.raw_output_max_chars is None
            else override_cfg.raw_output_max_chars
        ),
    }
    return ModelSettings.model_validate(merged)


def create_agent_model(settings: AppSettings, agent_name: str):
    """按 agent 名称创建最终生效的对话模型。

    当前这层只服务“主对话 / need specialist / supply specialist”这类对话模型。
    标签抽取模型继续走单独的 `create_tagging_model(...)`。
    """

    cfg = _resolve_agent_model_settings(settings, agent_name)
    return create_chat_model(
        provider=cfg.provider,
        model=cfg.model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
        extra_body=cfg.extra_body,
        log_raw_output=cfg.log_raw_output,
        raw_output_max_chars=cfg.raw_output_max_chars,
        # specialist 同样启用 keepalive + 禁代理，避免 Clash 系统代理劫持导致 90s 卡顿。
        http_socket_options=_default_keepalive_socket_options() if _ENABLE_TCP_KEEPALIVE else (),
    )


def create_tagging_model(settings: AppSettings):
    """创建标签抽取模型。

    如果没有显式配置标签模型，则直接复用主模型，
    这样在配置最少的情况下也能跑通整条链路。
    """
    cfg = settings.tagging_model
    if cfg.model:
        return create_chat_model(
            provider=cfg.provider,
            model=cfg.model,
            base_url=cfg.base_url or settings.model.base_url,
            api_key=cfg.api_key or settings.model.api_key,
            temperature=cfg.temperature,
            timeout=cfg.timeout,
            max_retries=cfg.max_retries,
            extra_body=cfg.extra_body,
            log_raw_output=cfg.log_raw_output,
            raw_output_max_chars=cfg.raw_output_max_chars,
            # 标签抽取同样走内网 LLM 端点，keepalive + 禁代理统一启用。
            http_socket_options=_default_keepalive_socket_options() if _ENABLE_TCP_KEEPALIVE else (),
        )
    return create_main_model(settings)


def create_conversation_title_model(settings: AppSettings):
    """创建会话标题生成模型。

    这是一个独立 HTTP API 的旁路模型：
    - 不走 agent graph；
    - 不复用 tagging prompt；
    - 但仍必须走统一模型工厂，继承 keepalive、禁代理、extra_body、超时重试等
      已经在主链路验证过的底层行为。

    配置策略：
    - 优先读取 `settings.conversation_title_model`；
    - 对仍为空的 `model/base_url/api_key` 字段，回退到 `settings.model`；
    - 这样可以同时满足“专用配置独立存在”和“最少配置即可跑通”。
    """

    cfg = settings.conversation_title_model
    return create_chat_model(
        provider=cfg.provider,
        model=cfg.model or settings.model.model,
        base_url=cfg.base_url or settings.model.base_url,
        api_key=cfg.api_key or settings.model.api_key,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
        extra_body=cfg.extra_body,
        log_raw_output=cfg.log_raw_output,
        raw_output_max_chars=cfg.raw_output_max_chars,
        # 标题模型同样走内网 LLM 端点，keepalive + 禁代理统一启用。
        http_socket_options=_default_keepalive_socket_options() if _ENABLE_TCP_KEEPALIVE else (),
    )
