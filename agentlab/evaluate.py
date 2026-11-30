"""测试集管理与批量评测：任务成功率、成本与延迟统计、失败归因汇总。

``run_suite`` 接受一个 ``planner_factory(test_case) -> planner``，为每个用例生成
planner：离线评测用脚本化 planner（可注入失败行为），真实运行用统一的 LLM planner。
"""
from __future__ import annotations

from typing import Callable

from .failures import classify, distribution
from .harness import Harness
from .judge import LLMJudge, all_passed, evaluate_assertions, reference_from_case
from .models import (AgentConfig, CaseResult, EvalReport, FailureType, TestCase,
                     TestSuite)


def run_case(harness: Harness, agent_config: AgentConfig, test_case: TestCase,
             planner: Callable, trace_sink: Callable | None = None,
             judge: LLMJudge | None = None) -> CaseResult:
    trace = harness.run(test_case.query, agent_config, test_case, planner)
    assertions = evaluate_assertions(trace, test_case)
    passed = all_passed(assertions)

    # 第二层评价：确定性断言通过后，由 LLM-as-a-Judge 做语义复核（可选）。
    judge_note = ""
    if passed and judge is not None:
        verdict = judge.judge_sync(test_case.query, trace.answer, reference_from_case(test_case))
        assertions["llm_judge"] = bool(verdict.get("passed", False))
        passed = bool(verdict.get("passed", False))
        judge_note = str(verdict.get("rationale", "")) if not passed else ""

    # 即便断言全部通过，也要检查轨迹中的工具异常/循环等可靠性问题，避免被掩盖为成功。
    failure, reason = classify(trace, test_case, passed=passed)
    if failure != FailureType.NONE:
        passed = False
        reason = reason or judge_note

    # 把评测结论写回轨迹：失败归因与断言结果属于轨迹的一部分，必须随轨迹持久化，
    # 否则轨迹回放页看到的将永远是"全成功"，与评测报告的失败分布自相矛盾。
    trace.failure = failure
    trace.failure_reason = reason
    trace.assertions = {k: bool(v) for k, v in assertions.items()}
    if not passed and trace.status == "SUCCESS":
        trace.status = "FAILED"
    if trace_sink is not None:
        trace_sink(trace)

    return CaseResult(task_id=test_case.task_id, passed=passed, assertions=assertions,
                      failure=failure, failure_reason=reason,
                      latency_ms=trace.total_latency_ms, tool_calls=trace.tool_call_count,
                      tokens=trace.token_usage.total, cost=trace.cost, answer=trace.answer)


def run_suite(harness: Harness, agent_config: AgentConfig, suite: TestSuite,
              planner_factory: Callable[[TestCase], Callable],
              trace_sink: Callable | None = None,
              judge: LLMJudge | None = None) -> EvalReport:
    results = [run_case(harness, agent_config, case, planner_factory(case), trace_sink, judge)
               for case in suite.cases]
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failure_dist = distribution([(r.failure, r.failure_reason) for r in results])
    return EvalReport(
        agent_version=agent_config.version,
        suite_id=suite.suite_id,
        total=total,
        passed=passed,
        success_rate=round(passed / total, 4) if total else 0.0,
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0,
        avg_tool_calls=round(sum(r.tool_calls for r in results) / total, 3) if total else 0.0,
        total_cost=round(sum(r.cost for r in results), 6),
        total_tokens=sum(r.tokens for r in results),
        failure_distribution=failure_dist,
        cases=results,
    )
