"""Agent 失败类型自动归因。

基于执行轨迹（Trace）与测试用例（TestCase）的确定性规则，把一次失败定位到
八种根因之一。规则是确定性的、可解释的，用于离线评测与仪表盘归因统计；
可在其上叠加 LLM-as-a-Judge 做语义化归因（见 judge.py）。
"""
from __future__ import annotations

import json
from typing import Any

from .models import FailureType, StepStatus, TestCase, Trace

RETRIEVAL_KEYWORDS = ("search", "retrieve", "lookup", "find", "query", "fetch", "get")


def _is_retrieval_tool(name: str | None) -> bool:
    if not name:
        return False
    return any(k in name.lower() for k in RETRIEVAL_KEYWORDS)


def _is_empty_result(result: Any) -> bool:
    if result is None:
        return True
    if isinstance(result, (dict, list)) and len(result) == 0:
        return True
    if isinstance(result, dict):
        for key in ("items", "results", "data", "matches", "documents"):
            if key in result and result[key] in (None, [], {}):
                return True
    return False


def _key(step) -> tuple:
    args = step.arguments or {}
    return (step.tool_name, json.dumps(args, ensure_ascii=False, sort_keys=True))


def _consecutive_cycle(steps: list) -> bool:
    """相邻两步是相同 (tool, args)：agent 卡在循环里。"""
    keys = [_key(s) for s in steps if s.kind == "tool"]
    return any(keys[i] == keys[i + 1] for i in range(len(keys) - 1))


def _nonconsecutive_duplicate(steps: list) -> bool:
    """同一 (tool, args) 非连续地重复出现：agent 丢失了首次执行的状态。"""
    seen: dict[tuple, int] = {}
    for i, s in enumerate(steps):
        if s.kind != "tool":
            continue
        k = _key(s)
        if k in seen and i - seen[k] > 1:
            return True
        seen[k] = i
    return False


def classify(trace: Trace, test_case: TestCase, passed: bool) -> tuple[FailureType, str]:
    """返回 (失败类型, 归因说明)。成功且无异常时返回 (NONE, "")。"""
    tool_steps = [s for s in trace.steps if s.kind == "tool"]

    # 1) 终止异常：循环 / 预算耗尽（未能在步数内完成）
    if _consecutive_cycle(tool_steps):
        return FailureType.TERMINATION, "陷入循环：反复调用同一工具且参数不变"
    if trace.status == "BUDGET_EXHAUSTED":
        return FailureType.TERMINATION, "未能在步数预算内完成（可能提前规划不足）"

    # 2) 执行异常：工具抛异常 / 超时
    for s in tool_steps:
        if s.status == StepStatus.ERROR:
            return FailureType.EXECUTION, f"工具 {s.tool_name} 执行超时或异常"

    # 3) 参数错误：工具参数未通过校验
    for s in tool_steps:
        if s.status == StepStatus.INVALID_ARGS:
            return FailureType.ARGUMENT, f"工具 {s.tool_name} 参数不正确"

    # 4) 工具选择错误：未知工具 / 禁止工具 / 无关工具
    for s in tool_steps:
        if s.status == StepStatus.UNKNOWN_TOOL:
            return FailureType.TOOL_SELECTION, f"选择了不存在的工具 {s.tool_name}"
        if s.tool_name in test_case.forbidden_tools:
            return FailureType.TOOL_SELECTION, f"选择了错误工具 {s.tool_name}（任务禁止）"
    if test_case.relevant_tools:
        for s in tool_steps:
            if s.tool_name not in test_case.relevant_tools:
                return FailureType.TOOL_SELECTION, f"选择了与任务无关的工具 {s.tool_name}"

    # 5) 检索错误：检索类工具未返回关键证据
    for s in tool_steps:
        if _is_retrieval_tool(s.tool_name) and _is_empty_result(s.result):
            return FailureType.RETRIEVAL, f"检索工具 {s.tool_name} 未返回关键证据"

    # 6) 状态丢失：非连续地重复调用同一工具（忘记已获取的结果）
    if _nonconsecutive_duplicate(tool_steps):
        return FailureType.STATE, "任务状态丢失：重复执行已完成的工具调用"

    # 7) 规划错误：遗漏完成任务所需的步骤
    if test_case.required_tools:
        called = {s.tool_name for s in tool_steps}
        missing = [t for t in test_case.required_tools if t not in called]
        if missing:
            return FailureType.PLANNING, f"任务规划遗漏关键步骤：{missing}"

    # 8) 推理错误：工具与证据正确，但最终结论错误
    if not passed:
        return FailureType.REASONING, "工具执行与证据均正确，但最终结论错误"

    return FailureType.NONE, ""


def distribution(results: list[tuple[FailureType, str]]) -> dict[str, int]:
    """把归因结果汇总为失败类型分布（键为 FailureType 值）。"""
    counts: dict[str, int] = {}
    for ft, _ in results:
        if ft != FailureType.NONE:
            counts[ft.value] = counts.get(ft.value, 0) + 1
    return counts
