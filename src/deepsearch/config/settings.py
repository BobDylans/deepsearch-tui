from __future__ import annotations

"""项目统一配置中心。

复用 family-agent 的配置模式，删除所有业务子配置（画像/燃气/技能工坊/钉钉），
新增 RAG 检索配置。

环境变量约定：
- 统一前缀：`AGENT_`
- 嵌套分隔符：`__`
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .env_runtime import prepare_runtime_env_for_current_repo


class ModelSettings(BaseSettings):
    """主对话模型配置。

    服务于 agent 的主对话场景。切换模型厂商从这里下手，不改业务代码。
    """

    provider: Literal["openai"] = "openai"
    model: str = "qwen3.7-plus-fast"
    base_url: str = "https://fastai.enncloud.cn/v1"
    api_key: str = ""
    temperature: float = 0.3
    timeout: float = 30.0
    max_retries: int = 2
    # 某些 OpenAI-compatible provider 要求显式透传额外字段才会返回 reasoning_content。
    extra_body: dict[str, Any] = Field(default_factory=dict)
    # 默认关闭原始输出日志，避免生产环境放大日志量。
    log_raw_output: bool = False
    # 限制单条原始输出的最大字符数。
    raw_output_max_chars: int = 4000


class AgentModelOverrideSettings(BaseSettings):
    """单个 agent 的模型覆盖配置。

    不填的字段继续继承 `model`，只覆盖需要差异化的字段。
    """

    provider: Literal["openai"] | None = None
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float | None = None
    timeout: float | None = None
    max_retries: int | None = None
    extra_body: dict[str, Any] | None = None
    log_raw_output: bool | None = None
    raw_output_max_chars: int | None = None


class TaggingModelSettings(BaseSettings):
    """标签抽取模型配置。

    留空则回退复用主对话模型。
    """

    provider: Literal["openai"] = "openai"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.0
    timeout: float = 30.0
    max_retries: int = 2
    extra_body: dict[str, Any] = Field(default_factory=dict)
    log_raw_output: bool = False
    raw_output_max_chars: int = 4000


class BackendSettings(BaseSettings):
    """DeepAgents backend 配置。

    `type` 决定底层文件/状态存储方式：
    - `state`: 只放在线程状态里；
    - `store`: 放在共享 store 中；
    - `filesystem`: 映射本地磁盘；
    - `composite`: 按路径路由到不同 backend。
    """

    model_config = SettingsConfigDict(extra="ignore")

    type: Literal["store", "state", "filesystem", "composite"] = "filesystem"
    filesystem_root: str = "./data"
    virtual_mode: bool = True
    skills_route: str = "/skills/"
    memory_route: str = "/memory/"
    workspace_route: str = "/workspace/"
    session_route: str = "/session/"


class RagSettings(BaseSettings):
    """RAG 检索配置。

    ChromaDB 向量数据库 + embedding 模型配置。
    """

    model_config = SettingsConfigDict(extra="ignore")

    # ChromaDB 持久化目录
    persist_dir: str = "./data/chromadb"
    # 默认检索结果数
    default_top_k: int = 5
    # 默认相似度度量
    distance_metric: Literal["cosine", "l2", "ip"] = "cosine"
    # Embedding 模型配置
    # 默认用本地 HuggingFace 模型，避免依赖外部 API
    embedding_provider: Literal["openai", "local"] = "local"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_base_url: str = ""
    embedding_api_key: str = ""


class AgentRuntimeSettings(BaseSettings):
    """Agent 行为层配置。"""

    model_config = SettingsConfigDict(extra="ignore")

    # 默认 system prompt（实际由 dynamic_prompt 动态注入，这里只是兜底）
    system_prompt: str = (
        "你是一个深度检索助手，帮助用户进行深度信息检索和分析。"
    )
    # 服务端时区，用于 prompt 中的时间行
    system_timezone: str = "Asia/Shanghai"
    # 是否把 provider 返回的原始 reasoning_content 接入 thinking trace
    thinking_reasoning_trace_enabled: bool = True
    # 仅用于排查动态 prompt 注入问题，默认关闭
    log_system_prompt_debug: bool = False


class MemorySettings(BaseSettings):
    """对话记忆管理配置。

    滑动窗口策略：最近 window_size 条消息直接保留，
    更早的消息用 LLM 摘要压缩。
    """

    model_config = SettingsConfigDict(extra="ignore")

    # 最近 N 条消息直接保留（不摘要）
    window_size: int = 10
    # 超过 N 条消息才触发摘要（避免短对话也调 LLM）
    summary_threshold: int = 12
    # 摘要最大 token 数
    summary_max_tokens: int = 500


class RuntimeApiSettings(BaseSettings):
    """LangGraph runtime API 配置。

    服务于"图内再投递后台 run"的场景（如后台记忆抽取）。
    """

    enabled: bool = False
    base_url: str = "http://127.0.0.1:8124"
    api_key: str = ""
    timeout: float = 10.0
    public_graph_id: str = "deepsearch_main"


class AppSettings(BaseSettings):
    """整个应用的顶层配置对象。

    精简版：只保留模型/backend/RAG/agent 行为/runtime API 五组配置。
    """

    model: ModelSettings = Field(default_factory=ModelSettings)
    agent_models: dict[str, AgentModelOverrideSettings] = Field(default_factory=dict)
    tagging_model: TaggingModelSettings = Field(default_factory=TaggingModelSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    agent: AgentRuntimeSettings = Field(default_factory=AgentRuntimeSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    runtime_api: RuntimeApiSettings = Field(default_factory=RuntimeApiSettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_prefix="AGENT_",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def load_settings() -> AppSettings:
    """加载并缓存配置对象。

    缓存原因：配置在进程内稳定，避免重复解析 .env，让 load_settings() 成为廉价统一入口。
    """
    # .env 缺失时保底生成（测试/脚本/REPL 可能绕过 launcher 直接调配置层）
    if not Path(".env").is_file():
        prepare_runtime_env_for_current_repo()
    return AppSettings()
