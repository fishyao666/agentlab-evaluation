"""AgentLab 核心数据模型。

围绕"一次 Agent 任务执行的完整轨迹（Trace）"组织：执行轨迹、配置版本、测试
用例、断言、评测结果与失败归因。所有模型均用于 API 序列化与离线评测，金额
（成本）为浮点元，便于统计展示。
"""
from __future__ import annotations

import json
import os
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FailureType(str, Enum):
    """八种 Agent 失败类型（外加 NONE 表示成功）。"""
    NONE = "none"
    PLANNING = "planning"                 # 任务规划遗漏关键步骤
    TOOL_SELECTION = "tool_selection"     # 选择错误工具
    ARGUMENT = "argument"                 # 工具调用参数不正确
    RETRIEVAL = "retrieval"               # 未检索到关键证据
    STATE = "state"                       # 任务状态丢失
    EXECUTION = "execution"               # 工具执行超时或异常
    REASONING = "reasoning"               # 基于正确证据得出错误结论
    TERMINATION = "termination"           # 陷入循环或提前结束


FAILURE_LABELS = {
    FailureType.PLANNING: "任务规划错误",
    FailureType.TOOL_SELECTION: "工具选择错误",
    FailureType.ARGUMENT: "工具参数错误",
    FailureType.RETRIEVAL: "检索错误",
    FailureType.STATE: "状态丢失",
    FailureType.EXECUTION: "工具执行异常",
    FailureType.REASONING: "推理错误",
    FailureType.TERMINATION: "终止异常",
}


class StepStatus(str, Enum):
    OK = "OK"
    ERROR = "ERROR"                 # 工具执行抛异常/超时
    INVALID_ARGS = "INVALID_ARGS"   # 参数未通过 schema 校验
    UNKNOWN_TOOL = "UNKNOWN_TOOL"   # 调用了未注册的工具


class TraceStep(BaseModel):
    """轨迹中的一个步骤：规划决策或一次工具调用。"""
    model_config = ConfigDict(extra="forbid")
    step: int = Field(ge=0)
    kind: Literal["planner", "tool", "final"]
    tool_name: str | None = None
    arguments: dict | None = None
    result: Any | None = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0)
    status: StepStatus = StepStatus.OK


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Trace(BaseModel):
    """一次 Agent 任务执行的完整轨迹。"""
    model_config = ConfigDict(extra="forbid")
    run_id: str
    task_id: str = ""
    agent_version: str = ""
    model: str = ""
    query: str
    steps: list[TraceStep] = Field(default_factory=list)
    status: Literal["SUCCESS", "FAILED", "ERROR", "BUDGET_EXHAUSTED"] = "SUCCESS"
    answer: str = ""
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: float = Field(default=0.0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0)
    failure: FailureType = FailureType.NONE
    failure_reason: str = ""
    assertions: dict[str, Any] = Field(default_factory=dict)

    @property
    def tool_call_count(self) -> int:
        return sum(1 for s in self.steps if s.kind == "tool")


class AgentConfig(BaseModel):
    """Prompt 与 Agent 配置的一个版本（版本化管理的最小单元）。"""
    model_config = ConfigDict(extra="forbid")
    version: str = Field(min_length=1, max_length=40)
    system_prompt: str = ""
    model: str = "deepseek-chat"
    max_steps: int = Field(default=6, ge=1, le=100)
    tools: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Assertion(BaseModel):
    """对轨迹的确定性断言。"""
    model_config = ConfigDict(extra="forbid")
    type: Literal["answer_contains", "answer_not_contains", "answer_equals",
                  "tool_called", "tool_not_called", "tool_result_contains"]
    # 针对 answer 的断言用 value；针对 tool 的断言用 tool_name 与 value。
    value: str = ""
    tool_name: str | None = None


class TestCase(BaseModel):
    """一个测试用例：任务 + 断言 + 归因标注 + 工具 Mock 配置。"""
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=100)
    name: str = ""
    query: str = Field(min_length=1)
    assertions: list[Assertion] = Field(default_factory=list)
    # 用于 Planning / Tool Selection 归因：完成任务所需的工具与相关工具。
    required_tools: list[str] = Field(default_factory=list)
    relevant_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    # 期望的失败类型（离线归因验证用；SUCCESS 任务用 none）。
    expected_failure: FailureType = FailureType.NONE
    # 工具 Mock / 故障注入：{tool_name: {"result": ...} 或 {"error": ...} 或 {"timeout": true}}
    # 也接受 spec 列表，按同名工具调用顺序逐个消费（用于执行轨迹重放）。
    tool_mocks: dict[str, dict[str, Any] | list[dict[str, Any]]] = Field(default_factory=dict)


class TestSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suite_id: str = Field(min_length=1, max_length=100)
    name: str = ""
    cases: list[TestCase] = Field(default_factory=list)


class CaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str
    passed: bool
    assertions: dict[str, bool] = Field(default_factory=dict)
    failure: FailureType = FailureType.NONE
    failure_reason: str = ""
    latency_ms: float = 0.0
    tool_calls: int = 0
    tokens: int = 0
    cost: float = 0.0
    answer: str = ""


class EvalReport(BaseModel):
    """一次评测运行（一个版本在一个测试集上）的汇总结果。"""
    model_config = ConfigDict(extra="forbid")
    agent_version: str
    suite_id: str
    total: int = 0
    passed: int = 0
    success_rate: float = 0.0
    avg_latency_ms: float = 0.0
    avg_tool_calls: float = 0.0
    total_cost: float = 0.0
    total_tokens: int = 0
    failure_distribution: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)


class Thresholds(BaseModel):
    """质量阈值与回归门禁配置。"""
    model_config = ConfigDict(extra="forbid")
    min_success_rate: float = Field(default=0.85, ge=0, le=1)
    max_avg_latency_ms: float = Field(default=10000.0, ge=0)
    max_avg_tool_calls: float = Field(default=10.0, ge=0)
    max_cost_per_run: float = Field(default=1.0, ge=0)


# 模型定价：元 / 每百万 token（prompt, completion）。默认值作为确定性基线，
# 可用 ``AGENTLAB_PRICING_JSON`` 覆盖为真实账单价格，例如：
#   AGENTLAB_PRICING_JSON='{"gpt-4o":[18.0,54.0],"default":[1.0,3.0]}'
_DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "deepseek-chat": (2.0, 8.0),
    "deepseek-flash": (0.3, 1.2),
    "gpt-4o": (18.0, 54.0),
    "qwen-plus": (0.8, 2.0),
    "default": (1.0, 3.0),
}


def active_pricing() -> dict[str, tuple[float, float]]:
    """返回当前生效的定价表：默认基线 + 环境变量覆盖（启动时读取）。"""
    pricing = dict(_DEFAULT_PRICING)
    raw = os.environ.get("AGENTLAB_PRICING_JSON", "")
    if raw:
        try:
            override = json.loads(raw)
            if isinstance(override, dict):
                for name, pair in override.items():
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        pricing[str(name)] = (float(pair[0]), float(pair[1]))
        except (ValueError, TypeError):
            pass  # 非法配置忽略，回退到默认基线，不阻塞评测。
    return pricing


# 兼容旧代码里直接引用 ``PRICING`` 的地方（导入时快照）。
PRICING = active_pricing()


def model_cost(model: str, prompt_tokens: int, completion_tokens: int,
               pricing: dict[str, tuple[float, float]] | None = None) -> float:
    table = pricing if pricing is not None else active_pricing()
    key = model if model in table else "default"
    p, c = table[key]
    return round(prompt_tokens / 1e6 * p + completion_tokens / 1e6 * c, 6)
