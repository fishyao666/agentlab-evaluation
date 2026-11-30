"""多版本 A/B 对比。

在相同测试集上对比两个版本的评测报告，输出各指标的差异与失败分布变化，供开发者
判断"新版本是否真的优于旧版本"。
"""
from __future__ import annotations

from .models import EvalReport


def _delta(new: float, old: float) -> float:
    return round(new - old, 4)


def compare(a: EvalReport, b: EvalReport) -> dict:
    """对比 a（新）相对 b（基线）的变化。正值通常表示改善（成功率/成本除外）。"""
    return {
        "a_version": a.agent_version,
        "b_version": b.agent_version,
        "success_rate": {"a": a.success_rate, "b": b.success_rate,
                         "delta": _delta(a.success_rate, b.success_rate)},
        "avg_latency_ms": {"a": a.avg_latency_ms, "b": b.avg_latency_ms,
                           "delta": _delta(a.avg_latency_ms, b.avg_latency_ms)},
        "avg_tool_calls": {"a": a.avg_tool_calls, "b": b.avg_tool_calls,
                           "delta": _delta(a.avg_tool_calls, b.avg_tool_calls)},
        "total_cost": {"a": a.total_cost, "b": b.total_cost,
                       "delta": _delta(a.total_cost, b.total_cost)},
        "total_tokens": {"a": a.total_tokens, "b": b.total_tokens,
                         "delta": a.total_tokens - b.total_tokens},
        "failure_distribution_a": a.failure_distribution,
        "failure_distribution_b": b.failure_distribution,
        "verdict": _verdict(a, b),
    }


def _verdict(a: EvalReport, b: EvalReport) -> str:
    if a.success_rate > b.success_rate:
        return "improved"
    if a.success_rate < b.success_rate:
        return "regressed"
    # 成功率相同，比较成本与延迟
    if a.total_cost < b.total_cost or a.avg_latency_ms < b.avg_latency_ms:
        return "improved_efficiency"
    if a.total_cost > b.total_cost or a.avg_latency_ms > b.avg_latency_ms:
        return "worse_efficiency"
    return "no_change"
