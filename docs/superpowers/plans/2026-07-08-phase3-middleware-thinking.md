# Phase 3: Middleware + Thinking 改造实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 TUI 的思维轨迹面板和检索来源面板有数据，通过 middleware 链发送 custom 事件。

**Architecture:** 从 family-agent 复用事件协议（envelope 格式 `type=thinking` + `event_name=thinking.phase_started` 等），精简版 ThinkingMiddleware（去掉 child/parent handoff 和 need/supply 业务），deepsearch 特化 5 阶段，检索工具直接发 `retrieval_result` custom 事件，TUI 端适配 family-agent envelope 格式。

**Tech Stack:** LangGraph create_agent middleware (AgentMiddleware), langgraph `get_stream_writer()`, structlog, Textual RichLog widgets

## Global Constraints

- 所有命令在 `/home/ivan/Projects/deepsearch-tui` 目录下执行
- Python 3.13，`uv` 管理依赖
- 复用 family-agent 代码时，把 `from familyagent.` 替换为 `from deepsearch.`
- `sentence-transformers` 未安装，embedding 降级到 ChromaDB DefaultEmbeddingFunction（已实现）
- server 启动需要 `--allow-blocking` 标志
- 测试命令：`uv run pytest -q`
- server 启动命令：`uv run python src/deepsearch/cli/lang_dev.py dev --port 8124 --no-browser --allow-blocking`

---

## 文件结构

### 新建文件

| 文件 | 职责 |
|------|------|
| `src/deepsearch/utils/custom_event_envelope.py` | SSE event 公共 envelope builder |
| `src/deepsearch/runtime/__init__.py` | runtime 包初始化 |
| `src/deepsearch/runtime/stream_writer.py` | root stream writer ContextVar 管理 |
| `src/deepsearch/utils/runtime_ids.py` | run_id / thread_id 解析 helper |
| `src/deepsearch/middleware/__init__.py` | middleware 包初始化，惰性导出 |
| `src/deepsearch/middleware/event_identity.py` | EventIdentity dataclass + build_subject() |
| `src/deepsearch/middleware/analytics.py` | AnalyticsMiddleware — telemetry 事件 |
| `src/deepsearch/middleware/output_logging.py` | OutputLoggingMiddleware — structlog 日志 |
| `src/deepsearch/middleware/thinking_trace/__init__.py` | thinking_trace 子包初始化 |
| `src/deepsearch/middleware/thinking_trace/thinking_contract.py` | deepsearch 5 阶段枚举 |
| `src/deepsearch/middleware/thinking_trace/thinking_events.py` | emit_thinking_event() helper |
| `src/deepsearch/middleware/thinking_trace/thinking.py` | ThinkingMiddleware — 阶段编排 |
| `src/deepsearch/graphs/main/nodes/__init__.py` | nodes 子包初始化 |
| `src/deepsearch/graphs/main/nodes/context_loader.py` | RAG 预取节点 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `src/deepsearch/agents/agent_specs.py` | 加 `phase_titles_by_tool_name` 字段 |
| `src/deepsearch/agents/main/agent.py` | middleware 链接入 create_agent |
| `src/deepsearch/tools/search_tools.py` | vector_search/fulltext_search 发 retrieval_result 事件 |
| `src/deepsearch/graphs/main/graph.py` | 拓扑扩展：graph_entry → context_loader → main → graph_exit |
| `src/deepsearch/tui/event_bridge.py` | `_handle_custom` 适配 family-agent envelope 格式 |
| `src/deepsearch/tui/widgets/thinking_panel.py` | 适配 thinking envelope 事件流 |
| `tests/test_event_bridge.py` | 更新测试适配新协议 |

---

## Task 1: SSE Event Envelope Builder

**Files:**
- Create: `src/deepsearch/utils/custom_event_envelope.py`
- Create: `src/deepsearch/utils/__init__.py` (如果不存在)
- Test: `tests/test_custom_event_envelope.py`

**Interfaces:**
- Produces: `build_custom_event_envelope(event_type, schema_version, event_name, context, subject, business, payload, tags=None) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_custom_event_envelope.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_custom_event_envelope.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'deepsearch.utils.custom_event_envelope'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/utils/__init__.py
```

```python
# src/deepsearch/utils/custom_event_envelope.py
from __future__ import annotations

"""自定义 SSE event 的公共 envelope builder。

不理解具体业务，只负责固定顶层字段 + 隔离可变引用。
analytics / thinking 复用同一套骨架。
"""

from datetime import datetime, timezone
from typing import Any, Mapping


def _utc_now_iso() -> str:
    """生成 UTC ISO8601 时间戳，时区后缀固定为 Z。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _dict_copy(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """把 mapping 归一化为普通 dict，隔离可变引用。"""
    if not isinstance(value, Mapping):
        return {}
    return dict(value)


def build_custom_event_envelope(
    *,
    event_type: str,
    schema_version: str,
    event_name: str,
    context: Mapping[str, Any] | None,
    subject: Mapping[str, Any] | None,
    business: Mapping[str, Any] | None,
    payload: Mapping[str, Any] | None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """构建自定义 SSE 事件的共享 envelope。"""
    return {
        "type": event_type,
        "schema_version": schema_version,
        "event_name": event_name,
        "emitted_at": _utc_now_iso(),
        "tags": list(tags or []),
        "context": _dict_copy(context),
        "subject": _dict_copy(subject),
        "business": _dict_copy(business),
        "payload": _dict_copy(payload),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_custom_event_envelope.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/utils/__init__.py src/deepsearch/utils/custom_event_envelope.py tests/test_custom_event_envelope.py
git commit -m "Phase 3 Task 1: SSE event envelope builder"
```

---

## Task 2: Root Stream Writer + Runtime IDs

**Files:**
- Create: `src/deepsearch/runtime/__init__.py`
- Create: `src/deepsearch/runtime/stream_writer.py`
- Create: `src/deepsearch/utils/runtime_ids.py`
- Test: `tests/test_runtime_helpers.py`

**Interfaces:**
- Produces: `set_root_stream_writer(writer) -> Token`, `get_root_stream_writer() -> Any | None`, `reset_root_stream_writer(token) -> None`
- Produces: `resolve_run_id(runtime=None, config=None, default="unknown-run") -> str`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_runtime_helpers.py
"""runtime helpers 测试：stream writer ContextVar + run_id 解析。"""

from deepsearch.runtime.stream_writer import (
    get_root_stream_writer,
    reset_root_stream_writer,
    set_root_stream_writer,
)
from deepsearch.utils.runtime_ids import resolve_run_id


def test_stream_writer_set_get_reset():
    """set → get → reset 流程正确。"""
    assert get_root_stream_writer() is None

    token = set_root_stream_writer(lambda x: None)
    assert get_root_stream_writer() is not None

    reset_root_stream_writer(token)
    assert get_root_stream_writer() is None


def test_resolve_run_id_from_config():
    """从 config.configurable.run_id 解析 run_id。"""
    config = {"configurable": {"run_id": "r-123"}}
    assert resolve_run_id(config=config) == "r-123"


def test_resolve_run_id_default():
    """无 config 时返回默认值。"""
    assert resolve_run_id(config=None, default="fallback") == "fallback"


def test_resolve_run_id_from_top_level():
    """从 config 顶层 run_id 解析。"""
    config = {"run_id": "r-top", "configurable": {}}
    assert resolve_run_id(config=config) == "r-top"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_runtime_helpers.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/runtime/__init__.py
```

```python
# src/deepsearch/runtime/stream_writer.py
from __future__ import annotations

"""Root stream writer ContextVar 管理。

middleware / thinking / analytics 通过 get_root_stream_writer() 取 writer，
在 graph 入口节点设置 root writer，确保 custom events 能冒泡到 SSE。
"""

from contextvars import ContextVar, Token
from typing import Any


_root_stream_writer_var: ContextVar[Any | None] = ContextVar(
    "_root_stream_writer_var", default=None
)


def set_root_stream_writer(writer: Any | None) -> Token[Any | None]:
    """安装当前执行上下文的 root stream writer。"""
    return _root_stream_writer_var.set(writer)


def get_root_stream_writer() -> Any | None:
    """返回当前 root stream writer，未安装则返回 None。"""
    return _root_stream_writer_var.get()


def reset_root_stream_writer(token: Token[Any | None]) -> None:
    """恢复到之前的 root stream writer。"""
    _root_stream_writer_var.reset(token)
```

```python
# src/deepsearch/utils/runtime_ids.py
from __future__ import annotations

"""运行时 ID 解析 helper。

middleware 场景经常拿不到完整 config，需要多级 fallback。
"""

from typing import Any, Mapping


def resolve_run_id(
    *,
    runtime: Any | None = None,
    config: Mapping[str, Any] | None = None,
    default: str = "unknown-run",
) -> str:
    """解析当前运行的稳定 run_id。

    取值顺序：
    1. runtime.execution_info.run_id
    2. 显式 config["run_id"]
    3. 显式 config["configurable"]["run_id"]
    4. get_config()["run_id"]
    5. get_config()["configurable"]["run_id"]
    6. default
    """
    # 1. runtime.execution_info
    if runtime is not None:
        exec_info = getattr(runtime, "execution_info", None)
        if exec_info is not None:
            rid = getattr(exec_info, "run_id", "") or ""
            if rid:
                return rid

    # 2-3. 显式 config
    if isinstance(config, Mapping):
        rid = config.get("run_id", "")
        if rid:
            return str(rid)
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            rid = configurable.get("run_id", "")
            if rid:
                return str(rid)

    # 4-5. get_config() fallback
    try:
        from langgraph.config import get_config

        ctx_config = get_config()
    except Exception:
        ctx_config = None

    if isinstance(ctx_config, Mapping):
        rid = ctx_config.get("run_id", "")
        if rid:
            return str(rid)
        configurable = ctx_config.get("configurable")
        if isinstance(configurable, Mapping):
            rid = configurable.get("run_id", "")
            if rid:
                return str(rid)

    return default
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_runtime_helpers.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/runtime/ src/deepsearch/utils/runtime_ids.py tests/test_runtime_helpers.py
git commit -m "Phase 3 Task 2: root stream writer + runtime ID helpers"
```

---

## Task 3: EventIdentity + build_subject

**Files:**
- Create: `src/deepsearch/middleware/__init__.py`
- Create: `src/deepsearch/middleware/event_identity.py`
- Test: `tests/test_event_identity.py`

**Interfaces:**
- Produces: `AgentRole(StrEnum)` — 只有 `MAIN`
- Produces: `EventIdentity(agent_role, agent_spec=None, ...)` frozen dataclass
- Produces: `build_subject(identity, producer_type=None, component_type=None, component_name=None) -> dict[str, str]`
- Consumes: `MainAgentSpec` from `deepsearch.agents.agent_specs`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_event_identity.py
"""EventIdentity + build_subject 测试。"""

from deepsearch.middleware.event_identity import (
    AgentRole,
    EventIdentity,
    build_subject,
)
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def test_identity_from_spec():
    """从 agent_spec 推导 agent_name / domain / graph_scope。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    assert identity.agent_name == "deepsearch_main"
    assert identity.domain == "search"
    assert identity.graph_scope == "main"
    assert identity.agent_role == "main"


def test_identity_with_overrides():
    """override 字段优先于 spec 推导。"""
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_spec=MAIN_AGENT_SPEC,
        agent_name_override="custom_name",
        domain_override="custom_domain",
    )
    assert identity.agent_name == "custom_name"
    assert identity.domain == "custom_domain"


def test_identity_without_spec():
    """无 spec 时用 override 字段。"""
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_name_override="my_agent",
        domain_override="my_domain",
        graph_scope_override="my_scope",
    )
    assert identity.agent_name == "my_agent"
    assert identity.domain == "my_domain"
    assert identity.graph_scope == "my_scope"


def test_build_subject():
    """build_subject 生成完整 subject dict。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    subject = build_subject(identity)
    assert subject["producer_type"] == "middleware"
    assert subject["component_type"] == "agent"
    assert subject["agent_name"] == "deepsearch_main"
    assert subject["agent_role"] == "main"
    assert subject["domain"] == "search"


def test_build_subject_with_overrides():
    """build_subject 的 override 参数优先。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    subject = build_subject(
        identity,
        component_type="tool",
        component_name="vector_search",
    )
    assert subject["component_type"] == "tool"
    assert subject["component_name"] == "vector_search"
    assert subject["agent_name"] == "deepsearch_main"  # 仍来自 identity
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_identity.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/middleware/__init__.py
"""middleware 包：惰性导出避免循环依赖。"""
```

```python
# src/deepsearch/middleware/event_identity.py
from __future__ import annotations

"""稳定事件身份模型。

让 agent_name / domain / graph_scope 在装配期冻结，
middleware / analytics / thinking 共享同一套身份来源。
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class AgentRole(StrEnum):
    """deepsearch 只有 main agent，不需要 need/supply。"""

    MAIN = "main"


@dataclass(frozen=True)
class EventIdentity:
    """事件身份，在装配期冻结。

    优先从 agent_spec 推导 agent_name/domain/graph_scope。
    override 字段为显式覆写，优先级更高。
    """

    agent_role: AgentRole
    agent_spec: Any | None = None  # MainAgentSpec，用 Any 避免循环导入
    producer_type: str = "middleware"
    component_type: str = "agent"
    component_name_override: str = ""
    agent_name_override: str = ""
    domain_override: str = ""
    graph_scope_override: str = ""

    @property
    def agent_name(self) -> str:
        if self.agent_name_override:
            return self.agent_name_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "agent_name", "")
        return ""

    @property
    def domain(self) -> str:
        if self.domain_override:
            return self.domain_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "domain", "")
        return ""

    @property
    def graph_scope(self) -> str:
        if self.graph_scope_override:
            return self.graph_scope_override
        if self.agent_spec is not None:
            return getattr(self.agent_spec, "graph_scope", "")
        return "main"

    @property
    def component_name(self) -> str:
        return self.component_name_override or self.agent_name


def build_subject(
    identity: EventIdentity,
    *,
    producer_type: str | None = None,
    component_type: str | None = None,
    component_name: str | None = None,
) -> dict[str, str]:
    """把 identity 转成 subject dict。"""
    return {
        "producer_type": producer_type or identity.producer_type,
        "component_type": component_type or identity.component_type,
        "component_name": component_name or identity.component_name,
        "agent_name": identity.agent_name,
        "agent_role": str(identity.agent_role),
        "domain": identity.domain,
        "graph_scope": identity.graph_scope,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_identity.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/middleware/__init__.py src/deepsearch/middleware/event_identity.py tests/test_event_identity.py
git commit -m "Phase 3 Task 3: EventIdentity + build_subject"
```

---

## Task 4: Thinking Contract (deepsearch 5 阶段枚举)

**Files:**
- Create: `src/deepsearch/middleware/thinking_trace/__init__.py`
- Create: `src/deepsearch/middleware/thinking_trace/thinking_contract.py`
- Test: `tests/test_thinking_contract.py`

**Interfaces:**
- Produces: `ThinkingPhaseId(StrEnum)` — UNDERSTANDING_QUERY / RETRIEVING / ANALYZING / SYNTHESIZING / RESPONDING
- Produces: `ThinkingStepStatus(StrEnum)` — PENDING / ACTIVE / COMPLETED / FAILED
- Produces: `ThinkingRunStatus(StrEnum)` — ACTIVE / COMPLETED / FAILED
- Produces: `PHASE_TITLES: dict[str, str]` — phase_id → 中文标题
- Produces: `TOOL_PHASE_MAP: dict[str, str]` — tool_name → phase_id

- [ ] **Step 1: Write the failing test**

```python
# tests/test_thinking_contract.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_contract.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/middleware/thinking_trace/__init__.py
```

```python
# src/deepsearch/middleware/thinking_trace/thinking_contract.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_contract.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/middleware/thinking_trace/ tests/test_thinking_contract.py
git commit -m "Phase 3 Task 4: deepsearch thinking 阶段枚举"
```

---

## Task 5: emit_thinking_event Helper

**Files:**
- Create: `src/deepsearch/middleware/thinking_trace/thinking_events.py`
- Test: `tests/test_thinking_events.py`

**Interfaces:**
- Produces: `emit_thinking_event(event_name, payload=None, *, runtime=None, config=None, writer=None, tags=None, subject=None, subject_overrides=None, business=None) -> bool`
- Consumes: `build_custom_event_envelope` from Task 1
- Consumes: `EventIdentity`, `build_subject` from Task 3
- Consumes: `get_root_stream_writer` from Task 2

- [ ] **Step 1: Write the failing test**

```python
# tests/test_thinking_events.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_events.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/middleware/thinking_trace/thinking_events.py
from __future__ import annotations

"""Thinking custom-event helper。

复用官方 custom stream 作为 thinking 原始事件通道。
fail-open：找不到 writer 不抛错，返回 False。
"""

from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity, build_subject
from deepsearch.runtime.stream_writer import get_root_stream_writer
from deepsearch.utils.custom_event_envelope import build_custom_event_envelope

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_official_noop_writer(writer: Callable[[Any], None] | None) -> bool:
    """识别 LangGraph 官方注入的 no-op stream writer。"""
    if writer is None:
        return True
    return (
        getattr(writer, "__name__", "") == "_no_op_stream_writer"
        and getattr(writer, "__module__", "").startswith("langgraph.")
    )


def _resolve_writer(
    writer: Callable[[Any], None] | None,
    runtime: Any | None,
) -> Callable[[Any], None] | None:
    """按显式 writer → get_stream_writer() → runtime.stream_writer → root_stream_writer 顺序解析。"""
    if writer is not None:
        return writer

    try:
        from langgraph.config import get_stream_writer

        resolved = get_stream_writer()
    except Exception:
        resolved = None

    if callable(resolved) and not _is_official_noop_writer(resolved):
        return resolved

    runtime_writer = getattr(runtime, "stream_writer", None) if runtime is not None else None
    if callable(runtime_writer) and not _is_official_noop_writer(runtime_writer):
        return runtime_writer

    # 最后 fallback：root stream writer (ContextVar)
    root_writer = get_root_stream_writer()
    if callable(root_writer):
        return root_writer

    logger.warning("thinking_event_writer_missing")
    return None


def _build_context(runtime: Any | None, config: Any | None) -> dict[str, Any]:
    """汇总运行时上下文。"""
    context: dict[str, str] = {
        "thread_id": "",
        "run_id": "",
        "assistant_id": "",
        "graph_id": "",
        "checkpoint_ns": "",
        "tool_call_id": "",
    }
    if runtime is not None:
        execution_info = getattr(runtime, "execution_info", None)
        server_info = getattr(runtime, "server_info", None)
        if execution_info:
            context["thread_id"] = getattr(execution_info, "thread_id", "") or ""
            context["run_id"] = getattr(execution_info, "run_id", "") or ""
            context["checkpoint_ns"] = getattr(execution_info, "checkpoint_ns", "") or ""
        if server_info:
            context["assistant_id"] = getattr(server_info, "assistant_id", "") or ""
            context["graph_id"] = getattr(server_info, "graph_id", "") or ""
        context["tool_call_id"] = getattr(runtime, "tool_call_id", "") or ""

    # 补读 get_config()
    if not context["run_id"] or not context["thread_id"]:
        try:
            from langgraph.config import get_config

            ctx_config = get_config()
        except Exception:
            ctx_config = None

        if isinstance(ctx_config, Mapping):
            configurable = ctx_config.get("configurable")
            if isinstance(configurable, Mapping):
                context["thread_id"] = context["thread_id"] or (configurable.get("thread_id") or "")
                context["run_id"] = context["run_id"] or (configurable.get("run_id") or "")
                context["checkpoint_ns"] = context["checkpoint_ns"] or (configurable.get("checkpoint_ns") or "")

    return context


def emit_thinking_event(
    event_name: str,
    payload: dict[str, Any] | None = None,
    *,
    runtime: Any | None = None,
    config: Any | None = None,
    writer: Callable[[Any], None] | None = None,
    tags: list[str] | None = None,
    subject: EventIdentity | None = None,
    subject_overrides: Mapping[str, str] | None = None,
    business: Mapping[str, Any] | None = None,
) -> bool:
    """发出一条 thinking custom event。

    返回 True 表示找到 writer 并写出，False 表示无可用 writer。
    """
    resolved_writer = _resolve_writer(writer, runtime)
    if resolved_writer is None:
        return False

    subject_dict = (
        build_subject(
            subject,
            producer_type=(subject_overrides or {}).get("producer_type"),
            component_type=(subject_overrides or {}).get("component_type"),
            component_name=(subject_overrides or {}).get("component_name"),
        )
        if subject is not None
        else {}
    )

    event = build_custom_event_envelope(
        event_type="thinking",
        schema_version="thinking_event/v1",
        event_name=event_name,
        context=_build_context(runtime, config),
        subject=subject_dict,
        business=business,
        payload=dict(payload or {}),
        tags=tags,
    )

    logger.debug("thinking_event_emitted", event_name=event_name)
    resolved_writer(event)
    return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_events.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/middleware/thinking_trace/thinking_events.py tests/test_thinking_events.py
git commit -m "Phase 3 Task 5: emit_thinking_event helper"
```

---

## Task 6: Retrieval Result Custom Event (工具中直接发送)

**Files:**
- Modify: `src/deepsearch/tools/search_tools.py` — 加 `_emit_retrieval_result` helper + 在 vector_search/fulltext_search 中调用
- Test: `tests/test_retrieval_event.py`

**Interfaces:**
- Produces: `_emit_retrieval_result(query, tool_name, results) -> None` — fail-open helper
- Consumes: `get_stream_writer()` from langgraph

- [ ] **Step 1: Write the failing test**

```python
# tests/test_retrieval_event.py
"""retrieval_result custom 事件发送测试。"""

from unittest.mock import patch
from deepsearch.tools.search_tools import _emit_retrieval_result


def test_emit_retrieval_result_with_writer():
    """有 stream writer 时发送 retrieval_result 事件。"""
    captured = []

    def mock_writer(event):
        captured.append(event)

    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=mock_writer):
        _emit_retrieval_result(
            query="如何优化性能",
            tool_name="vector_search",
            results=[
                {"source": "doc.md", "score": 0.89, "content": "内容...", "collection": "test"},
            ],
        )

    assert len(captured) == 1
    event = captured[0]
    assert event["type"] == "custom"
    assert event["name"] == "retrieval_result"
    assert event["data"]["query"] == "如何优化性能"
    assert event["data"]["tool"] == "vector_search"
    assert len(event["data"]["results"]) == 1
    assert event["data"]["results"][0]["source"] == "doc.md"
    assert event["data"]["total"] == 1


def test_emit_retrieval_result_no_writer():
    """无 stream writer 时不抛错。"""
    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=None):
        # 不应抛异常
        _emit_retrieval_result("test", "vector_search", [])


def test_emit_retrieval_result_empty_results():
    """空结果列表也正常发送。"""
    captured = []
    with patch("deepsearch.tools.search_tools.get_stream_writer", return_value=lambda e: captured.append(e)):
        _emit_retrieval_result("无匹配查询", "fulltext_search", [])

    assert len(captured) == 1
    assert captured[0]["data"]["total"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_retrieval_event.py -v`
Expected: FAIL with `ImportError: cannot import name '_emit_retrieval_result'`

- [ ] **Step 3: Modify search_tools.py — add import, helper, and calls**

In `src/deepsearch/tools/search_tools.py`:

**3a. Add import after `from langchain_core.tools import tool`:**

```python
from langgraph.config import get_stream_writer
```

**3b. Add `_emit_retrieval_result` helper after `_get_retrieval_service()`:**

```python
def _emit_retrieval_result(
    query: str,
    tool_name: str,
    results: list[dict[str, Any]],
) -> None:
    """发送 retrieval_result custom 事件到 SSE 流。

    TUI SourcePanel 消费此事件展示检索结果表格。
    fail-open：无 writer 时不抛错。
    """
    try:
        writer = get_stream_writer()
    except Exception:
        return

    if writer is None:
        return

    # 检查是否是 no-op writer
    if (
        getattr(writer, "__name__", "") == "_no_op_stream_writer"
        and getattr(writer, "__module__", "").startswith("langgraph.")
    ):
        return

    event = {
        "type": "custom",
        "name": "retrieval_result",
        "data": {
            "query": query,
            "tool": tool_name,
            "results": results,
            "total": len(results),
        },
    }
    try:
        writer(event)
    except Exception:
        pass  # fail-open
```

**3c. In `vector_search`, add event emission before `if not results:`:**

```python
    # 发送 retrieval_result custom 事件（TUI SourcePanel 消费）
    _emit_retrieval_result(query, "vector_search", results)
```

**3d. In `fulltext_search`, add event emission before `return output` (after the `if len(output) > 3000:` block):**

```python
    # 发送 retrieval_result custom 事件
    _emit_retrieval_result(
        query,
        "fulltext_search",
        [{"source": "fulltext", "score": 0.0, "content": output[:500], "collection": directory}],
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_retrieval_event.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tools/search_tools.py tests/test_retrieval_event.py
git commit -m "Phase 3 Task 6: retrieval_result custom event in search tools"
```

---

## Task 7: ThinkingMiddleware (精简版)

**Files:**
- Create: `src/deepsearch/middleware/thinking_trace/thinking.py`
- Test: `tests/test_thinking_middleware.py`

**Interfaces:**
- Produces: `ThinkingMiddleware(AgentMiddleware)` — `__init__(*, identity, reasoning_trace_enabled=True)`, hooks: `abefore_agent`, `awrap_model_call`, `awrap_tool_call`, `aafter_agent`
- Consumes: `emit_thinking_event` from Task 5
- Consumes: `ThinkingPhaseId`, `ThinkingStepStatus`, `ThinkingRunStatus`, `PHASE_TITLES`, `TOOL_PHASE_MAP` from Task 4
- Consumes: `get_root_stream_writer` from Task 2
- Consumes: `EventIdentity` from Task 3

- [ ] **Step 1: Write the failing test**

```python
# tests/test_thinking_middleware.py
"""ThinkingMiddleware 精简版测试。"""

import pytest
from unittest.mock import MagicMock, patch

from deepsearch.middleware.thinking_trace.thinking import ThinkingMiddleware
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def _make_middleware(captured_events):
    """创建带事件捕获的 ThinkingMiddleware。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)

    def mock_writer(event):
        captured_events.append(event)

    mw = ThinkingMiddleware(identity=identity, reasoning_trace_enabled=False)
    return mw, mock_writer


@pytest.mark.asyncio
async def test_before_agent_emits_phase_started():
    """abefore_agent 激活 UNDERSTANDING_QUERY 阶段。"""
    captured = []
    mw, writer = _make_middleware(captured)

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        await mw.abefore_agent({"messages": []}, runtime=None)

    phase_events = [e for e in captured if e["event_name"] == "thinking.phase_started"]
    assert len(phase_events) == 1
    assert phase_events[0]["payload"]["phase_id"] == "understanding_query"
    assert phase_events[0]["payload"]["status"] == "active"


@pytest.mark.asyncio
async def test_wrap_tool_call_emits_entry_added():
    """awrap_tool_call 发 entry_added 事件。"""
    captured = []
    mw, writer = _make_middleware(captured)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "tool result"

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        result = await mw.awrap_tool_call(request, handler)

    assert result == "tool result"
    entry_events = [e for e in captured if e["event_name"] == "thinking.entry_added"]
    assert len(entry_events) >= 1


@pytest.mark.asyncio
async def test_after_agent_emits_completed():
    """aafter_agent 发 thinking.completed 事件。"""
    captured = []
    mw, writer = _make_middleware(captured)

    with patch("deepsearch.middleware.thinking_trace.thinking.get_root_stream_writer", return_value=writer):
        await mw.aafter_agent({"messages": []}, runtime=None)

    completed_events = [e for e in captured if e["event_name"] == "thinking.completed"]
    assert len(completed_events) == 1
    assert completed_events[0]["payload"]["status"] == "completed"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_middleware.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/middleware/thinking_trace/thinking.py
from __future__ import annotations

"""ThinkingMiddleware 精简版。

family-agent 的 1400 行版本包含大量 need/supply child handoff 逻辑。
deepsearch 只有一个 main agent，去掉所有 child/parent 逻辑，
保留核心：阶段编排 + tool fact entry + 收口。

阶段推进：
- abefore_agent → UNDERSTANDING_QUERY
- awrap_tool_call → 根据 TOOL_PHASE_MAP 推进到 RETRIEVING / ANALYZING
- awrap_model_call after → 无 tool_calls 时推进到 RESPONDING
- aafter_agent → RESPONDING + completed
"""

from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity
from deepsearch.middleware.thinking_trace.thinking_contract import (
    PHASE_TITLES,
    ThinkingPhaseId,
    ThinkingRunStatus,
    ThinkingStepStatus,
    TOOL_PHASE_MAP,
)
from deepsearch.middleware.thinking_trace.thinking_events import emit_thinking_event
from deepsearch.runtime.stream_writer import get_root_stream_writer

logger = get_logger(__name__)


class ThinkingMiddleware(AgentMiddleware):
    """deepsearch 精简版 thinking middleware。

    只负责 main agent 的阶段编排和 custom 事件发送。
    不做 durable UI 卡片推送（只用 custom stream）。
    不做 child handoff（单 agent 不需要）。
    """

    def __init__(
        self,
        *,
        identity: EventIdentity,
        reasoning_trace_enabled: bool = True,
    ) -> None:
        super().__init__()
        self._identity = identity
        self._agent_name = identity.agent_name
        self._reasoning_trace_enabled = reasoning_trace_enabled
        self._current_phase: str = ThinkingPhaseId.UNDERSTANDING_QUERY.value

    def _subject_overrides(self) -> dict[str, str]:
        return {
            "producer_type": "middleware",
            "component_type": "agent",
            "component_name": self._agent_name,
        }

    def _emit(
        self,
        event_name: str,
        payload: dict[str, Any],
        *,
        runtime: Any | None = None,
    ) -> None:
        """fail-open 发 thinking 事件。"""
        emit_thinking_event(
            event_name,
            payload=payload,
            runtime=runtime,
            tags=[self._agent_name],
            subject=self._identity,
            subject_overrides=self._subject_overrides(),
            business={"scene": "deepsearch"},
            writer=get_root_stream_writer(),
        )

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """agent 启动：激活 UNDERSTANDING_QUERY 阶段。"""
        self._current_phase = ThinkingPhaseId.UNDERSTANDING_QUERY.value

        self._emit(
            "thinking.phase_started",
            payload={
                "phase_id": ThinkingPhaseId.UNDERSTANDING_QUERY.value,
                "default_title": PHASE_TITLES[ThinkingPhaseId.UNDERSTANDING_QUERY.value],
                "status": ThinkingStepStatus.ACTIVE.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )
        return None

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """模型调用：执行后根据 tool_calls 推进阶段。"""
        response = await handler(request)

        ai_msg = None
        if hasattr(response, "ai_message"):
            ai_msg = response.ai_message
        elif isinstance(response, AIMessage):
            ai_msg = response

        tool_calls = list(ai_msg.tool_calls) if ai_msg and getattr(ai_msg, "tool_calls", None) else []

        if not tool_calls:
            self._current_phase = ThinkingPhaseId.RESPONDING.value
            self._emit(
                "thinking.phase_started",
                payload={
                    "phase_id": ThinkingPhaseId.RESPONDING.value,
                    "status": ThinkingStepStatus.ACTIVE.value,
                    "agent_name": self._agent_name,
                    "source": "middleware",
                },
                runtime=getattr(request, "runtime", None),
            )

        return response

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """工具调用：before 发 entry_added，after 推进到 ANALYZING。"""
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        runtime = getattr(request, "runtime", None)

        target_phase = TOOL_PHASE_MAP.get(tool_name, ThinkingPhaseId.ANALYZING.value)
        self._current_phase = target_phase

        self._emit(
            "thinking.phase_started",
            payload={
                "phase_id": target_phase,
                "status": ThinkingStepStatus.ACTIVE.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )

        self._emit(
            "thinking.entry_added",
            payload={
                "phase_id": target_phase,
                "entry": {
                    "entry_id": f"tool:{tool_name}:{tool_call.get('id', '')}",
                    "kind": "fact",
                    "text": f"正在调用工具: {tool_name}",
                    "agent_name": self._agent_name,
                },
            },
            runtime=runtime,
        )

        result = await handler(request)

        self._current_phase = ThinkingPhaseId.ANALYZING.value
        self._emit(
            "thinking.entry_added",
            payload={
                "phase_id": ThinkingPhaseId.ANALYZING.value,
                "entry": {
                    "entry_id": f"tool_done:{tool_name}:{tool_call.get('id', '')}",
                    "kind": "fact",
                    "text": f"工具 {tool_name} 执行完成",
                    "agent_name": self._agent_name,
                },
            },
            runtime=runtime,
        )

        return result

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """agent 结束：发 thinking.completed。"""
        self._current_phase = ThinkingPhaseId.RESPONDING.value

        self._emit(
            "thinking.completed",
            payload={
                "phase_id": ThinkingPhaseId.RESPONDING.value,
                "status": ThinkingStepStatus.COMPLETED.value,
                "run_status": ThinkingRunStatus.COMPLETED.value,
                "workflow_status": ThinkingRunStatus.COMPLETED.value,
                "agent_name": self._agent_name,
                "source": "middleware",
            },
            runtime=runtime,
        )
        return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_thinking_middleware.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/middleware/thinking_trace/thinking.py tests/test_thinking_middleware.py
git commit -m "Phase 3 Task 7: ThinkingMiddleware 精简版"
```

---

## Task 8: AnalyticsMiddleware + OutputLoggingMiddleware (精简版)

**Files:**
- Create: `src/deepsearch/middleware/analytics.py`
- Create: `src/deepsearch/middleware/output_logging.py`
- Test: `tests/test_analytics_middleware.py`

**Interfaces:**
- Produces: `AnalyticsMiddleware(AgentMiddleware)` — `__init__(*, identity)`, hooks: `awrap_model_call`, `awrap_tool_call`
- Produces: `OutputLoggingMiddleware(AgentMiddleware)` — `__init__(*, identity, log_system_prompt_debug=False)`, hooks: `awrap_tool_call`
- Consumes: `EventIdentity`, `build_subject` from Task 3
- Consumes: `get_root_stream_writer` from Task 2
- Consumes: `build_custom_event_envelope` from Task 1

- [ ] **Step 1: Write the failing test**

```python
# tests/test_analytics_middleware.py
"""AnalyticsMiddleware + OutputLoggingMiddleware 测试。"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage

from deepsearch.middleware.analytics import AnalyticsMiddleware
from deepsearch.middleware.output_logging import OutputLoggingMiddleware
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.agents.agent_specs import MAIN_AGENT_SPEC


def _make_analytics(captured):
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    mw = AnalyticsMiddleware(identity=identity)
    return mw, lambda e: captured.append(e)


@pytest.mark.asyncio
async def test_analytics_wrap_model_call():
    """awrap_model_call 发 model.before + model.after 事件。"""
    captured = []
    mw, writer = _make_analytics(captured)

    request = MagicMock()
    request.model = MagicMock()
    request.model.name = "qwen-test"
    request.messages = []
    request.system_message = None
    request.state = {"messages": []}
    request.tools = []
    request.runtime = None

    async def handler(req):
        return AIMessage(content="test response")

    with patch("deepsearch.middleware.analytics.get_root_stream_writer", return_value=writer):
        await mw.awrap_model_call(request, handler)

    before = [e for e in captured if e.get("event_name") == "model.before"]
    after = [e for e in captured if e.get("event_name") == "model.after"]
    assert len(before) == 1
    assert len(after) == 1
    assert after[0]["output"]["message_type"] == "AIMessage"


@pytest.mark.asyncio
async def test_analytics_wrap_tool_call():
    """awrap_tool_call 发 tool.before + tool.after 事件。"""
    captured = []
    mw, writer = _make_analytics(captured)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "result text"

    with patch("deepsearch.middleware.analytics.get_root_stream_writer", return_value=writer):
        await mw.awrap_tool_call(request, handler)

    before = [e for e in captured if e.get("event_name") == "tool.before"]
    after = [e for e in captured if e.get("event_name") == "tool.after"]
    assert len(before) == 1
    assert len(after) == 1


@pytest.mark.asyncio
async def test_output_logging_wrap_tool_call():
    """OutputLoggingMiddleware 记录 tool_input + tool_output 日志。"""
    identity = EventIdentity(agent_role=AgentRole.MAIN, agent_spec=MAIN_AGENT_SPEC)
    mw = OutputLoggingMiddleware(identity=identity)

    request = MagicMock()
    request.tool_call = {"name": "vector_search", "id": "tc1", "args": {"query": "test"}}
    request.state = {"messages": []}
    request.runtime = None

    async def handler(req):
        return "result text"

    result = await mw.awrap_tool_call(request, handler)
    assert result == "result text"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_analytics_middleware.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/deepsearch/middleware/analytics.py
from __future__ import annotations

"""AnalyticsMiddleware 精简版。

family-agent 版本包含 need/supply 字段摘要、Command/UI/interrupt 复杂摘要。
deepsearch 精简版只保留 model/tool telemetry 事件 + 计时。
"""

import time
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity, build_subject
from deepsearch.runtime.stream_writer import get_root_stream_writer
from deepsearch.utils.custom_event_envelope import build_custom_event_envelope

logger = get_logger(__name__)

_TEXT_PREVIEW = 200


def _truncate(text: Any, limit: int = _TEXT_PREVIEW) -> str:
    s = str(text) if not isinstance(text, str) else text
    return s[:limit] + ("..." if len(s) > limit else "")


def _tool_names(tools: list) -> list[str]:
    names = []
    for t in tools or []:
        name = getattr(t, "name", "")
        if not name:
            name = getattr(getattr(t, "tool", None), "name", "")
        if name:
            names.append(name)
    return names


class AnalyticsMiddleware(AgentMiddleware):
    """精简版 analytics：model/tool telemetry 事件 + 计时。"""

    def __init__(self, *, identity: EventIdentity) -> None:
        super().__init__()
        self._identity = identity
        self._agent_name = identity.agent_name
        self._call_count = 0

    def _overrides(self, component_type: str = "agent", component_name: str = "") -> dict[str, str]:
        return {
            "producer_type": "middleware",
            "component_type": component_type,
            "component_name": component_name or self._agent_name,
        }

    def _emit_telemetry(
        self,
        event_scope: str,
        event_phase: str,
        *,
        runtime: Any | None = None,
        input_data: dict | None = None,
        output_data: dict | None = None,
        metrics: dict | None = None,
    ) -> None:
        writer = get_root_stream_writer()
        if writer is None:
            return

        subject = build_subject(self._identity, **self._overrides())
        envelope = build_custom_event_envelope(
            event_type="telemetry",
            schema_version="telemetry_event/v1",
            event_name=f"{event_scope}.{event_phase}",
            context={},
            subject=subject,
            business={"scene": "deepsearch"},
            payload={},
            tags=[self._agent_name],
        )
        envelope["event_scope"] = event_scope
        envelope["event_phase"] = event_phase
        envelope["input"] = input_data or {}
        envelope["output"] = output_data or {}
        envelope["metrics"] = metrics or {}

        try:
            writer(envelope)
        except Exception:
            pass

    async def awrap_model_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        self._call_count += 1
        call_no = self._call_count
        model_name = getattr(getattr(request, "model", None), "name", "unknown")
        runtime = getattr(request, "runtime", None)

        self._emit_telemetry(
            "model", "before",
            runtime=runtime,
            input_data={
                "agent": self._agent_name,
                "model": model_name,
                "llm_call_no": call_no,
                "message_count": len(getattr(request, "messages", [])),
                "available_tools": _tool_names(getattr(request, "tools", [])),
            },
        )

        start = time.monotonic()
        try:
            response = await handler(request)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            self._emit_telemetry(
                "model", "after",
                runtime=runtime,
                output_data={"result_type": "error", "error": _truncate(exc, 200)},
                metrics={"duration_ms": round(elapsed_ms, 1)},
            )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000

        ai_msg = None
        if hasattr(response, "ai_message"):
            ai_msg = response.ai_message
        elif isinstance(response, AIMessage):
            ai_msg = response

        tool_calls = list(ai_msg.tool_calls) if ai_msg and getattr(ai_msg, "tool_calls", None) else []
        text_preview = _truncate(ai_msg.content) if ai_msg else ""

        self._emit_telemetry(
            "model", "after",
            runtime=runtime,
            output_data={
                "message_type": "AIMessage" if ai_msg is not None else "",
                "text_preview": text_preview,
                "tool_calls": [{"name": tc.get("name", ""), "id": tc.get("id", "")} for tc in tool_calls],
                "tool_call_count": len(tool_calls),
            },
            metrics={"duration_ms": round(elapsed_ms, 1), "tool_call_count": len(tool_calls)},
        )
        return response

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        runtime = getattr(request, "runtime", None)
        args = tool_call.get("args", {})

        self._emit_telemetry(
            "tool", "before",
            runtime=runtime,
            input_data={
                "agent": self._agent_name,
                "tool_name": tool_name,
                "tool_call_id": tool_call.get("id", ""),
                "arguments": {k: _truncate(v, 80) for k, v in (args or {}).items()},
            },
        )

        start = time.monotonic()
        try:
            result = await handler(request)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            self._emit_telemetry(
                "tool", "after",
                runtime=runtime,
                output_data={"result_type": "error", "error": _truncate(exc, 200)},
                metrics={"duration_ms": round(elapsed_ms, 1)},
            )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000
        result_preview = _truncate(result)

        self._emit_telemetry(
            "tool", "after",
            runtime=runtime,
            output_data={
                "result_type": type(result).__name__.lower() if result is not None else "empty",
                "result_preview": result_preview,
            },
            metrics={"duration_ms": round(elapsed_ms, 1)},
        )
        return result
```

```python
# src/deepsearch/middleware/output_logging.py
from __future__ import annotations

"""OutputLoggingMiddleware 精简版。

只记录扁平 structlog 日志（tool_input / tool_output），
不发 custom event，不承担 telemetry contract。
"""

from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from structlog.stdlib import get_logger

from deepsearch.middleware.event_identity import EventIdentity

logger = get_logger(__name__)

_PREVIEW_LIMIT = 300
_ARG_VALUE_LIMIT = 80


def _truncate_preview(value: Any, limit: int = _PREVIEW_LIMIT) -> str:
    s = str(value) if not isinstance(value, str) else value
    return s[:limit] + ("..." if len(s) > limit else "")


class OutputLoggingMiddleware(AgentMiddleware):
    """扁平 structlog 日志：tool_input / tool_output。"""

    def __init__(
        self,
        *,
        identity: EventIdentity,
        log_system_prompt_debug: bool = False,
    ) -> None:
        super().__init__()
        self._identity = identity
        self._log_system_prompt_debug = log_system_prompt_debug

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        tool_call = getattr(request, "tool_call", {})
        tool_name = tool_call.get("name", "")
        args = tool_call.get("args", {})

        logger.info(
            "tool_input",
            agent_name=self._identity.agent_name,
            tool_name=tool_name,
            arg_keys=sorted((args or {}).keys()),
            arg_preview=_truncate_preview(
                ", ".join(f"{k}={_truncate_preview(v, _ARG_VALUE_LIMIT)}" for k, v in (args or {}).items())
            ),
        )

        try:
            result = await handler(request)
        except Exception as exc:
            logger.info(
                "tool_output",
                agent_name=self._identity.agent_name,
                tool_name=tool_name,
                result_type="error",
                error_type=type(exc).__name__,
                error=_truncate_preview(exc),
            )
            raise

        logger.info(
            "tool_output",
            agent_name=self._identity.agent_name,
            tool_name=tool_name,
            result_type=type(result).__name__.lower() if result is not None else "empty",
            result_preview=_truncate_preview(result),
        )
        return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_analytics_middleware.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/middleware/analytics.py src/deepsearch/middleware/output_logging.py tests/test_analytics_middleware.py
git commit -m "Phase 3 Task 8: AnalyticsMiddleware + OutputLoggingMiddleware 精简版"
```

---

## Task 9: Middleware 链接入 create_agent + Graph 拓扑扩展

**Files:**
- Modify: `src/deepsearch/agents/agent_specs.py` — 加 `phase_titles_by_tool_name` 字段
- Modify: `src/deepsearch/agents/main/agent.py` — middleware 链接入 create_agent
- Modify: `src/deepsearch/graphs/main/graph.py` — 设置 root stream writer + 拓扑保持不变（Phase 3 不加 context_loader，YAGNI）
- Test: `tests/test_agent_build.py`

**Interfaces:**
- Consumes: `ThinkingMiddleware`, `AnalyticsMiddleware`, `OutputLoggingMiddleware` from Tasks 7-8
- Consumes: `EventIdentity`, `AgentRole` from Task 3
- Consumes: `set_root_stream_writer` from Task 2

**设计说明：** graph 拓扑保持 `START → main → END`（不加 context_loader/graph_entry/graph_exit）。
原因：context_loader 的 RAG 预取功能在当前阶段是 YAGNI——agent 已经能自己调用检索工具，
预取只是优化。root stream writer 在 main_node 中设置即可让 middleware 的事件冒泡。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_build.py
"""agent 构建测试：验证 middleware 链接入。"""

from deepsearch.agents.main.agent import build_conversation_agent
from deepsearch.config import load_settings


def test_agent_builds_with_middleware():
    """agent 构建成功，包含 middleware 链。"""
    settings = load_settings()
    agent = build_conversation_agent(settings)
    assert agent is not None

    nodes = list(agent.get_graph().nodes.keys())
    assert "__start__" in nodes
    assert "model" in nodes
    assert "tools" in nodes
    assert "__end__" in nodes
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_agent_build.py -v`
Expected: 应该 PASS（agent 当前已能构建），但此测试验证 middleware 接入后仍正常

- [ ] **Step 3: Modify agent_specs.py**

```python
# src/deepsearch/agents/agent_specs.py — 完整替换
from __future__ import annotations

"""Agent spec：agent 静态配置。"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MainAgentSpec:
    """主对话 agent 静态配置。"""

    agent_name: str = "deepsearch_main"
    domain: str = "search"
    graph_scope: str = "main"
    # 工具名 → thinking 阶段标题（ThinkingMiddleware 用）
    phase_titles_by_tool_name: dict[str, str] = field(default_factory=lambda: {
        "vector_search": "正在检索文档",
        "fulltext_search": "正在检索文档",
        "read_document": "正在分析文档",
        "list_collections": "正在查看知识库",
    })


MAIN_AGENT_SPEC = MainAgentSpec()
```

- [ ] **Step 4: Modify agent.py — middleware 链接入**

在 `src/deepsearch/agents/main/agent.py` 中：

**4a. 在文件顶部 import 区追加（在 `from deepsearch.types import AgentType` 之后）：**

```python
from deepsearch.middleware.event_identity import AgentRole, EventIdentity
from deepsearch.middleware.analytics import AnalyticsMiddleware
from deepsearch.middleware.output_logging import OutputLoggingMiddleware
from deepsearch.middleware.thinking_trace.thinking import ThinkingMiddleware
```

**4b. 替换 `build_conversation_agent` 函数中的 create_agent 调用（把 `middleware=[conversation_prompt]` 改为完整 middleware 链）：**

将现有的 create_agent 调用替换为：

```python
    # middleware 链（顺序重要：prompt → analytics → logging → thinking）
    identity = EventIdentity(
        agent_role=AgentRole.MAIN,
        agent_spec=MAIN_AGENT_SPEC,
    )

    middleware = [
        conversation_prompt,                    # @dynamic_prompt
        AnalyticsMiddleware(identity=identity),
        OutputLoggingMiddleware(
            identity=identity,
            log_system_prompt_debug=settings.agent.log_system_prompt_debug if hasattr(settings.agent, 'log_system_prompt_debug') else False,
        ),
        ThinkingMiddleware(
            identity=identity,
            reasoning_trace_enabled=settings.agent.thinking_reasoning_trace_enabled,
        ),
    ]

    return create_agent(
        model=model,
        tools=tools,
        middleware=middleware,
        state_schema=DeepSearchStateSchema,
        name=MAIN_AGENT_SPEC.agent_name,
    )
```

- [ ] **Step 5: Modify graph.py — set root stream writer in main_node**

在 `src/deepsearch/graphs/main/graph.py` 中：

**5a. 在文件顶部 import 区追加：**

```python
from deepsearch.runtime.stream_writer import set_root_stream_writer, reset_root_stream_writer
```

**5b. 在 `main_node` 函数中，`agent.ainvoke` 之前设置 root writer，之后 reset：**

修改 `main_node` 函数体为：

```python
    async def main_node(
        state: DeepSearchState,
        config: Optional[RunnableConfig] = None,
    ) -> dict[str, Any]:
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
            result = await agent.ainvoke(state, config=config, subgraphs=True)
        except Exception as e:
            logger.error("deepsearch_main_node_error", error=str(e), exc_info=True)
            from langchain_core.messages import AIMessage
            return {
                "messages": [
                    AIMessage(content=f"抱歉，处理时出现错误: {e}")
                ]
            }
        finally:
            if writer_token is not None:
                reset_root_stream_writer(writer_token)

        result_dict = dict(result)

        logger.info(
            "deepsearch_main_node_done",
            result_keys=sorted(result_dict.keys()),
            message_count=len(result_dict.get("messages", [])),
        )

        return result_dict
```

- [ ] **Step 6: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_agent_build.py -v`
Expected: PASS

- [ ] **Step 7: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/agents/agent_specs.py src/deepsearch/agents/main/agent.py src/deepsearch/graphs/main/graph.py tests/test_agent_build.py
git commit -m "Phase 3 Task 9: middleware 链接入 create_agent + root stream writer"
```

---

## Task 10: TUI EventBridge + ThinkingPanel 适配 family-agent envelope

**Files:**
- Modify: `src/deepsearch/tui/event_bridge.py` — `_handle_custom` 适配 `type=thinking` envelope
- Modify: `src/deepsearch/tui/widgets/thinking_panel.py` — 适配 thinking 事件流
- Modify: `tests/test_event_bridge.py` — 更新测试

**Interfaces:**
- Consumes: thinking envelope 事件（`type=thinking`, `event_name=thinking.phase_started/entry_added/completed`）
- Consumes: retrieval_result 事件（`type=custom`, `name=retrieval_result`）

**协议说明：** family-agent 的 thinking 事件是 SSE `custom` 事件的 data payload，格式为 `{type: "thinking", event_name: "...", payload: {...}, ...}`。TUI 的 `_handle_custom` 需要按 `data["type"]` 路由：`thinking` → ThinkingPanel，`custom` + `name=retrieval_result` → SourcePanel。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_event_bridge.py — 追加新测试（保留已有测试）

import pytest
from unittest.mock import MagicMock
from deepsearch.tui.event_bridge import EventBridge


def _make_bridge():
    chat_log = MagicMock()
    thinking_panel = MagicMock()
    source_panel = MagicMock()
    return EventBridge(chat_log=chat_log, thinking_panel=thinking_panel, source_panel=source_panel)


@pytest.mark.asyncio
async def test_dispatch_thinking_phase_started():
    """thinking.phase_started 事件分发到 ThinkingPanel。"""
    bridge = _make_bridge()
    event = MagicMock()
    event.event_type = "custom"
    event.data = {
        "type": "thinking",
        "event_name": "thinking.phase_started",
        "payload": {"phase_id": "understanding_query", "status": "active"},
    }
    await bridge.dispatch(event)
    bridge.thinking_panel.update_trace.assert_called_once()


@pytest.mark.asyncio
async def test_dispatch_thinking_completed():
    """thinking.completed 事件分发到 ThinkingPanel。"""
    bridge = _make_bridge()
    event = MagicMock()
    event.event_type = "custom"
    event.data = {
        "type": "thinking",
        "event_name": "thinking.completed",
        "payload": {"status": "completed"},
    }
    await bridge.dispatch(event)
    bridge.thinking_panel.update_trace.assert_called_once()


@pytest.mark.asyncio
async def test_dispatch_retrieval_result():
    """retrieval_result 事件分发到 SourcePanel。"""
    bridge = _make_bridge()
    event = MagicMock()
    event.event_type = "custom"
    event.data = {
        "type": "custom",
        "name": "retrieval_result",
        "data": {"query": "test", "results": [{"source": "a.md", "score": 0.9}]},
    }
    await bridge.dispatch(event)
    bridge.source_panel.render_results.assert_called_once_with("test", [{"source": "a.md", "score": 0.9}])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_bridge.py -v`
Expected: FAIL — 旧测试期望 `type=ui, name=thinking_trace`，新测试期望 `type=thinking`

- [ ] **Step 3: Modify event_bridge.py — _handle_custom**

替换 `src/deepsearch/tui/event_bridge.py` 中的 `_handle_custom` 方法：

```python
    async def _handle_custom(self, data: dict[str, Any]) -> None:
        """处理 custom 事件（thinking / retrieval_result / telemetry）。

        family-agent envelope 格式：
        - thinking: {type: "thinking", event_name: "thinking.phase_started", payload: {...}}
        - retrieval_result: {type: "custom", name: "retrieval_result", data: {...}}
        - telemetry: {type: "telemetry", event_name: "model.before", ...}
        """
        event_type = data.get("type", "")

        if event_type == "thinking":
            # thinking 事件 → ThinkingPanel
            self.thinking_panel.update_trace(data)

        elif event_type == "custom" and data.get("name") == "retrieval_result":
            # retrieval_result 事件 → SourcePanel
            payload = data.get("data", {})
            query = payload.get("query", "")
            results = payload.get("results", [])
            self.source_panel.render_results(query, results)

        elif event_type == "telemetry":
            # telemetry 事件，调试日志
            logger.debug("telemetry: %s", data.get("event_name", ""))

        else:
            logger.debug("custom event: type=%s", event_type)
```

- [ ] **Step 4: Modify ThinkingPanel — adapt to thinking envelope**

替换 `src/deepsearch/tui/widgets/thinking_panel.py` 中的 `update_trace` 和 `_merge_trace` 方法：

```python
    def update_trace(self, event: dict[str, Any]) -> None:
        """更新思维轨迹（接收 family-agent thinking envelope 事件）。

        事件格式：
        - phase_started: {type: "thinking", event_name: "thinking.phase_started", payload: {phase_id, status, default_title?}}
        - entry_added: {type: "thinking", event_name: "thinking.entry_added", payload: {phase_id, entry: {entry_id, kind, text}}}
        - completed: {type: "thinking", event_name: "thinking.completed", payload: {status, run_status}}
        """
        event_name = event.get("event_name", "")
        payload = event.get("payload", {})

        if event_name == "thinking.phase_started":
            self._handle_phase_started(payload)
        elif event_name == "thinking.entry_added":
            self._handle_entry_added(payload)
        elif event_name == "thinking.completed":
            self._handle_completed(payload)

        self._render_trace()

    def _handle_phase_started(self, payload: dict[str, Any]) -> None:
        """处理 phase_started 事件。"""
        phase_id = payload.get("phase_id", "")
        title = payload.get("default_title", phase_id)
        status = payload.get("status", "active")

        self._current_trace["current_phase_id"] = phase_id
        self._current_trace["status"] = "active"

        # 添加或更新 step
        steps = self._current_trace.setdefault("steps", [])
        existing = None
        for s in steps:
            if s.get("id") == phase_id:
                existing = s
                break
        if existing is None:
            steps.append({"id": phase_id, "title": title, "status": status, "details": []})
        else:
            existing["status"] = status
            if title and not existing.get("title"):
                existing["title"] = title

    def _handle_entry_added(self, payload: dict[str, Any]) -> None:
        """处理 entry_added 事件。"""
        phase_id = payload.get("phase_id", "")
        entry = payload.get("entry", {})

        steps = self._current_trace.setdefault("steps", [])
        # 找到对应 phase 的 step
        step = None
        for s in steps:
            if s.get("id") == phase_id:
                step = s
                break
        if step is None:
            step = {"id": phase_id, "title": phase_id, "status": "active", "details": []}
            steps.append(step)

        # 追加 detail（去重 by entry_id）
        details = step.setdefault("details", [])
        entry_id = entry.get("entry_id", "")
        if entry_id and not any(d.get("entry_id") == entry_id for d in details):
            details.append(entry)

    def _handle_completed(self, payload: dict[str, Any]) -> None:
        """处理 completed 事件。"""
        self._current_trace["status"] = "done"
        self._current_trace.setdefault("final_result", {})
        self._current_trace["final_result"]["result_kind"] = payload.get("result_kind", "general_answer")
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest tests/test_event_bridge.py -v`
Expected: PASS

- [ ] **Step 6: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add src/deepsearch/tui/event_bridge.py src/deepsearch/tui/widgets/thinking_panel.py tests/test_event_bridge.py
git commit -m "Phase 3 Task 10: TUI EventBridge + ThinkingPanel 适配 family-agent envelope"
```

---

## Task 11: 端到端验证

**Files:** 无新文件，验证已实现功能

- [ ] **Step 1: Run all tests**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run pytest -q`
Expected: ALL PASS

- [ ] **Step 2: Start API server**

Run: `cd /home/ivan/Projects/deepsearch-tui && uv run python src/deepsearch/cli/lang_dev.py dev --port 8124 --no-browser --allow-blocking &`
Wait: ~10s
Expected: Server starts, `/ok` returns `{"ok":true}`

- [ ] **Step 3: Verify thinking events in SSE stream**

Run:
```bash
cd /home/ivan/Projects/deepsearch-tui && uv run python -c "
import asyncio
from deepsearch.tui.client import DeepSearchClient

async def test():
    client = DeepSearchClient('http://127.0.0.1:8124')
    await client.ensure_thread()
    
    thinking_events = []
    retrieval_events = []
    
    async for event in client.stream_message('搜索TUI架构'):
        et = event.event_type
        if et == 'custom':
            data = event.data
            if data.get('type') == 'thinking':
                thinking_events.append(data.get('event_name', ''))
            elif data.get('name') == 'retrieval_result':
                retrieval_events.append(data.get('data', {}).get('tool', ''))
    
    print(f'Thinking events: {thinking_events}')
    print(f'Retrieval events: {retrieval_events}')
    
    # 验证至少有 phase_started 和 completed
    assert 'thinking.phase_started' in thinking_events, 'Missing phase_started'
    assert 'thinking.completed' in thinking_events, 'Missing completed'
    
    print('✅ 端到端 thinking + retrieval 事件验证通过')
    await client.close()

asyncio.run(test())
"
```
Expected: thinking_events 包含 `thinking.phase_started` 和 `thinking.completed`，retrieval_events 包含工具名

- [ ] **Step 4: Commit final state**

```bash
cd /home/ivan/Projects/deepsearch-tui
git add -A
git commit -m "Phase 3 完成: Middleware + Thinking 改造"
```

---

## 验证标准

- [ ] `uv run pytest -q` 全部通过
- [ ] API server 启动成功，`/ok` 返回正常
- [ ] 发送检索类问题，SSE 流中出现 `thinking.phase_started` 事件
- [ ] SSE 流中出现 `thinking.entry_added` 事件（工具调用时）
- [ ] SSE 流中出现 `thinking.completed` 事件
- [ ] SSE 流中出现 `retrieval_result` custom 事件（vector_search/fulltext_search 时）
- [ ] TUI EventBridge 正确分发 thinking 和 retrieval_result 事件
