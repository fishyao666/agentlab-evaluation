"""AgentLab 自评测：验证评测平台本身是否可靠。

用合成场景离线验证：8 种失败类型的归因准确率、确定性断言、回归门禁，以及
执行轨迹的可复现性（同输入同轨迹，仅 run_id/时延不同）。
"""
from __future__ import annotations

import argparse
import json

from pydantic import BaseModel, ConfigDict, Field

from agent_core.runtime import Tool

from .failures import classify
from .gate import gate
from .harness import Harness
from .judge import evaluate_assertions
from .models import (AgentConfig, Assertion, EvalReport, FailureType, TestCase,
                     Thresholds)


# ---- 演示工具 ----
class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)


def _search(query: str) -> dict:
    return {"items": ["房源A", "房源B"]}


class ComputeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expr: str = Field(min_length=1)


def _compute(expr: str) -> dict:
    return {"value": 42}


TOOLS = [Tool("search", SearchArgs, _search), Tool("compute", ComputeArgs, _compute)]


def _scripted(actions: list[dict]):
    def planner(state, tool_specs):
        idx = state["steps"]
        if idx < len(actions):
            return actions[idx]
        return {"type": "final", "answer": "done"}
    return planner


def _case(task_id: str, **kw) -> TestCase:
    return TestCase(task_id=task_id, **kw)


def _classify_case(test_case: TestCase, actions: list[dict],
                   harness: Harness, config: AgentConfig):
    trace = harness.run(test_case.query, config, test_case, _scripted(actions))
    assertions = evaluate_assertions(trace, test_case)
    passed = all(assertions.values())
    return classify(trace, test_case, passed), trace


# 8 种失败场景 + 1 个成功场景（task_id -> (TestCase, actions, 期望失败类型)）
def _scenarios():
    cfg = AgentConfig(version="v0.0", model="deepseek-chat", max_steps=10,
                      tools=["search", "compute"])
    harness = Harness(TOOLS)
    search_ok = {"type": "tool", "name": "search", "arguments": {"query": "房源"}}

    scenarios = {
        "planning": (_case("planning", query="查房源并计算",
                           required_tools=["search", "compute"],
                           assertions=[Assertion(type="answer_contains", value="42")]),
                     [search_ok],
                     FailureType.PLANNING),
        "tool_selection": (_case("tool_selection", query="查房源",
                                 forbidden_tools=["compute"],
                                 assertions=[Assertion(type="answer_contains", value="房源")]),
                           [{"type": "tool", "name": "compute", "arguments": {"expr": "1+1"}}],
                           FailureType.TOOL_SELECTION),
        "argument": (_case("argument", query="查房源",
                           assertions=[Assertion(type="answer_contains", value="房源")]),
                     [{"type": "tool", "name": "search", "arguments": {"query": ""}}],
                     FailureType.ARGUMENT),
        "retrieval": (_case("retrieval", query="查房源",
                            tool_mocks={"search": {"result": {"items": []}}},
                            assertions=[Assertion(type="answer_contains", value="房源")]),
                      [search_ok],
                      FailureType.RETRIEVAL),
        "state": (_case("state", query="查房源并计算",
                        required_tools=["search", "compute"],
                        assertions=[Assertion(type="answer_contains", value="42")]),
                  [search_ok,
                   {"type": "tool", "name": "compute", "arguments": {"expr": "1+1"}},
                   search_ok],
                  FailureType.STATE),
        "execution": (_case("execution", query="查房源",
                            tool_mocks={"search": {"timeout": True}},
                            assertions=[Assertion(type="answer_contains", value="房源")]),
                      [search_ok],
                      FailureType.EXECUTION),
        "reasoning": (_case("reasoning", query="查房源",
                            assertions=[Assertion(type="answer_contains", value="房源A")]),
                      [search_ok,
                       {"type": "final", "answer": "没有找到任何房源"}],
                      FailureType.REASONING),
        "termination": (_case("termination", query="查房源",
                              assertions=[Assertion(type="answer_contains", value="房源")]),
                        [search_ok, search_ok, search_ok],
                        FailureType.TERMINATION),
        "success": (_case("success", query="查房源",
                          assertions=[Assertion(type="answer_contains", value="房源A")]),
                    [search_ok,
                     {"type": "final", "answer": "找到房源A"}],
                    FailureType.NONE),
    }
    return harness, cfg, scenarios


def metric_failure_classification() -> dict:
    harness, cfg, scenarios = _scenarios()
    correct = total = 0
    details = []
    for name, (case, actions, expected) in scenarios.items():
        (got, reason), _ = _classify_case(case, actions, harness, cfg)
        ok = got == expected
        correct += int(ok)
        total += 1
        details.append({"scenario": name, "expected": expected.value,
                        "got": got.value, "ok": ok, "reason": reason})
    return {"name": "失败归因准确率", "value": round(correct / total, 4),
            "correct": correct, "total": total, "details": details}


def metric_replay_determinism() -> dict:
    harness, cfg, scenarios = _scenarios()
    case, actions, _ = scenarios["success"]
    t1 = harness.run(case.query, cfg, case, _scripted(actions))
    t2 = harness.run(case.query, cfg, case, _scripted(actions))
    same_steps = [(s.kind, s.tool_name, s.arguments, s.result, s.status)
                  for s in t1.steps] == [(s.kind, s.tool_name, s.arguments, s.result, s.status)
                                         for s in t2.steps]
    return {"name": "执行轨迹回放一致性", "value": 1.0 if same_steps else 0.0,
            "same_steps": same_steps, "different_run_ids": t1.run_id != t2.run_id}


def metric_gate() -> dict:
    good = EvalReport(agent_version="v1", suite_id="s", total=10, passed=9,
                      success_rate=0.9, avg_latency_ms=3000, avg_tool_calls=5,
                      total_cost=1.0, total_tokens=1000)
    bad = EvalReport(agent_version="v2", suite_id="s", total=10, passed=7,
                     success_rate=0.7, avg_latency_ms=3000, avg_tool_calls=5,
                     total_cost=1.0, total_tokens=1000)
    th = Thresholds(min_success_rate=0.85)
    ok = gate(good, th)["passed"] is True and gate(bad, th)["passed"] is False
    # 回归检测：v3 低于 v1 基线应被门禁拦截
    regression = EvalReport(agent_version="v3", suite_id="s", total=10, passed=8,
                            success_rate=0.8, avg_latency_ms=3000, avg_tool_calls=5,
                            total_cost=1.0, total_tokens=1000)
    reg_blocked = gate(regression, th, baseline=good)["passed"] is False
    return {"name": "质量阈值与回归门禁", "value": 1.0 if (ok and reg_blocked) else 0.0,
            "gate_ok": ok, "regression_blocked": reg_blocked}


def evaluate() -> dict:
    metrics = [metric_failure_classification(), metric_replay_determinism(), metric_gate()]
    overall = round(sum(m["value"] for m in metrics) / len(metrics), 4)
    return {"metrics": metrics, "overall_pass_rate": overall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
    return int(evaluate()["overall_pass_rate"] < 1.0)


if __name__ == "__main__":
    raise SystemExit(main())
