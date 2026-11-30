"""演示数据生成：用真实评测引擎跑出仪表盘数据（非硬编码）。

以脚本化 planner 模拟 5 个配置版本的演进（v0.1 → v0.5 成功率递增），在同一个
演示测试集上真实运行 Harness + 断言 + 失败归因，产出成功率、延迟、工具调用、
成本与失败分布。数据是真实计算出来的，可离线复现。
"""
from __future__ import annotations

import hashlib

from agent_core.runtime import Tool
from pydantic import BaseModel, ConfigDict, Field

from .evaluate import run_suite
from .models import (AgentConfig, Assertion, FAILURE_LABELS, TestCase, TestSuite)

# ---- 演示工具：search 对特定 query 触发检索空 / 执行异常，用于真实故障注入 ----
class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)


def _search(query: str) -> dict:
    if query == "empty":
        return {"items": []}
    if query == "boom":
        raise RuntimeError("search timed out")
    return {"items": ["房源A", "房源B"]}


class ComputeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expr: str = Field(min_length=1)


def _compute(expr: str) -> dict:
    return {"value": 42}


def demo_tools() -> list[Tool]:
    return [Tool("search", SearchArgs, _search), Tool("compute", ComputeArgs, _compute)]


def demo_suite() -> TestSuite:
    cases = []
    for i in range(20):
        cases.append(TestCase(
            task_id=f"task_{i:02d}",
            name=f"演示任务 {i + 1}",
            query=f"查询房源 {i + 1}",
            required_tools=["search"],
            forbidden_tools=["compute"],
            assertions=[Assertion(type="answer_contains", value="房源A")],
        ))
    return TestSuite(suite_id="demo", name="演示回归测试集", cases=cases)


_TARGETS = {"v0.1": 0.40, "v0.2": 0.55, "v0.3": 0.68, "v0.4": 0.80, "v0.5": 0.88}


def demo_versions() -> list[AgentConfig]:
    return [AgentConfig(version=v, model="deepseek-chat", max_steps=8,
                        tools=["search", "compute"], system_prompt=f"系统提示词 {v}")
            for v in _TARGETS]


def _search_a(q): return {"type": "tool", "name": "search", "arguments": {"query": q},
                         "usage": {"prompt_tokens": 40, "completion_tokens": 12}}


def _compute_a(e): return {"type": "tool", "name": "compute", "arguments": {"expr": e},
                          "usage": {"prompt_tokens": 30, "completion_tokens": 10}}


def _final(a): return {"type": "final", "answer": a,
                       "usage": {"prompt_tokens": 20, "completion_tokens": 15}}


_BEHAVIORS = {
    "success":        [_search_a("房源"), _final("找到房源A")],
    "argument":       [_search_a(""), _final("没有更多信息")],
    "planning":       [_final("没有更多信息")],
    "tool_selection": [_compute_a("1+1"), _final("42")],
    "retrieval":      [_search_a("empty"), _final("未找到")],
    "execution":      [_search_a("boom"), _final("执行失败")],
    "reasoning":      [_search_a("房源"), _final("没有找到任何房源")],
    "termination":    [_search_a("房源"), _search_a("房源"), _search_a("房源")],
    "state":          [_search_a("房源"), _search_a("房源A"), _search_a("房源"), _final("未完成")],
}

# 失败类型名义权重（总计 100）：argument 35 / planning 25 / retrieval 20 /
# execution 12 / 其他 8（拆解为 reasoning 3 / tool_selection 3 /
# termination 1 / state 1）。用最大余数法按目标数量精确分配，避免二次取模
# 造成的分布失真。
_FAIL_WEIGHTS = [
    ("argument", 35), ("planning", 25), ("retrieval", 20), ("execution", 12),
    ("reasoning", 3), ("tool_selection", 3), ("termination", 1), ("state", 1),
]

_OUTCOMES_CACHE: dict[str, dict[str, str]] = {}


def _rank(version: str, task_id: str, salt: str) -> str:
    """稳定伪随机排序键：同一 (version, task_id, salt) 恒定，跨任务均匀分散。"""
    return hashlib.sha256(f"{version}:{task_id}:{salt}".encode()).hexdigest()


def _allocate_failures(count: int) -> list[str]:
    """按 _FAIL_WEIGHTS 比例把 count 个失败精确分配到各类型（最大余数法）。"""
    if count <= 0:
        return []
    total_w = sum(w for _, w in _FAIL_WEIGHTS)
    raw = [(w * count / total_w, kind) for kind, w in _FAIL_WEIGHTS]
    allocation = [int(value) for value, _ in raw]
    leftover = count - sum(allocation)
    order = sorted(
        range(len(raw)),
        key=lambda i: (-(raw[i][0] - allocation[i]), _FAIL_WEIGHTS[i][0]),
    )
    for i in order[:leftover]:
        allocation[i] += 1
    kinds: list[str] = []
    for (kind, _), n in zip(_FAIL_WEIGHTS, allocation):
        kinds.extend([kind] * n)
    # 稳定打散，避免失败类型与任务哈希顺序产生固定关联。
    return _shuffle_failures(kinds)


def _shuffle_failures(kinds: list[str]) -> list[str]:
    return [kind for _, kind in sorted(
        (hashlib.sha256(f"fail:{i}:{kind}".encode()).hexdigest(), kind)
        for i, kind in enumerate(kinds)
    )]


def _outcomes_for(version: str) -> dict[str, str]:
    """一次性为演示套件的全部任务分配结果，保证成功率与失败分布可复现。"""
    if version not in _OUTCOMES_CACHE:
        task_ids = [c.task_id for c in demo_suite().cases]
        success_count = round(_TARGETS[version] * len(task_ids))
        ordered = sorted(task_ids, key=lambda t: _rank(version, t, "success"))
        mapping = {t: "success" for t in ordered[:success_count]}
        failed = ordered[success_count:]
        for task_id, kind in zip(failed, _allocate_failures(len(failed))):
            mapping[task_id] = kind
        _OUTCOMES_CACHE[version] = mapping
    return _OUTCOMES_CACHE[version]


def _outcome(version: str, task_id: str) -> str:
    return _outcomes_for(version).get(task_id, "success")


def demo_planner_factory(version: str):
    def factory(case: TestCase):
        behavior = _outcome(version, case.task_id)
        actions = _BEHAVIORS[behavior]

        def planner(state, tool_specs):
            idx = state["steps"]
            if idx < len(actions):
                return actions[idx]
            return _final("done")
        return planner
    return factory


def build_demo_reports(harness, trace_sink=None):
    """真实跑出 5 个版本的评测报告（可选收集执行轨迹）。"""
    versions = demo_versions()
    suite = demo_suite()
    reports = {}
    for cfg in versions:
        reports[cfg.version] = run_suite(harness, cfg, suite,
                                         demo_planner_factory(cfg.version), trace_sink)
    return reports, versions, suite


def failure_percent(dist: dict) -> list[dict]:
    """把失败类型计数分布转换为饼图百分比（四舍五入补齐到 100）。"""
    total = sum(dist.values())
    if total == 0:
        return []
    items = [{"type": k, "label": FAILURE_LABELS.get(k, k), "value": round(v / total * 100)}
             for k, v in sorted(dist.items(), key=lambda x: -x[1])]
    # 四舍五入补齐到 100
    diff = 100 - sum(i["value"] for i in items)
    if items and diff:
        items[0]["value"] += diff
    return items


def demo_dashboard(reports: dict, versions: list[AgentConfig]) -> dict:
    latest = versions[-1].version
    r = reports[latest]
    # 失败分布汇总所有版本：单看最新版本可能只有个别失败，无法反映整体根因构成。
    aggregated: dict[str, int] = {}
    for version in versions:
        for kind, count in reports[version.version].failure_distribution.items():
            aggregated[kind] = aggregated.get(kind, 0) + count
    return {
        "summary": {
            "success_rate": r.success_rate,
            "avg_latency_ms": r.avg_latency_ms,
            "avg_tool_calls": r.avg_tool_calls,
        },
        "versions": [
            {"version": v.version,
             "success_rate": reports[v.version].success_rate,
             "avg_latency_ms": reports[v.version].avg_latency_ms,
             "avg_tool_calls": reports[v.version].avg_tool_calls}
            for v in versions
        ],
        "failure_distribution": failure_percent(aggregated),
    }
