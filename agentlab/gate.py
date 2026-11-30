"""质量阈值与回归测试门禁。

对评测报告应用硬性阈值（成功率、延迟、工具调用、成本），并在提供基线报告时做
回归检测：新版本的成功率不得低于基线。用于 CI 中的自动放行/阻断。
"""
from __future__ import annotations

from .models import EvalReport, Thresholds


def gate(report: EvalReport, thresholds: Thresholds,
         baseline: EvalReport | None = None) -> dict:
    per_run_cost = report.total_cost / report.total if report.total else 0.0
    checks = {
        "success_rate": report.success_rate >= thresholds.min_success_rate,
        "avg_latency_ms": report.avg_latency_ms <= thresholds.max_avg_latency_ms,
        "avg_tool_calls": report.avg_tool_calls <= thresholds.max_avg_tool_calls,
        "cost_per_run": per_run_cost <= thresholds.max_cost_per_run,
    }
    regression = None
    if baseline is not None:
        regression = report.success_rate >= baseline.success_rate
        checks["no_regression_vs_baseline"] = regression
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": thresholds.model_dump(),
        "per_run_cost": round(per_run_cost, 6),
    }
