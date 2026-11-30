from agentlab.evaluation import TOOLS, _case, _scripted, _scenarios
from agentlab.failures import classify
from agentlab.harness import Harness
from agentlab.judge import evaluate_assertions
from agentlab.models import (AgentConfig, Assertion, FailureType, StepStatus,
                             TestCase, TestSuite)
from agentlab.evaluate import run_case, run_suite


def test_failure_classification_all_eight_and_success():
    harness, cfg, scenarios = _scenarios()
    for name, (case, actions, expected) in scenarios.items():
        trace = harness.run(case.query, cfg, case, _scripted(actions))
        assertions = evaluate_assertions(trace, case)
        passed = all(assertions.values())
        got, reason = classify(trace, case, passed)
        assert got == expected, f"[{name}] expected {expected} got {got}: {reason}"


def test_harness_captures_tool_args_result_and_status():
    harness = Harness(TOOLS)
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="q", assertions=[
        Assertion(type="tool_called", tool_name="search")])
    trace = harness.run("q", cfg, case, _scripted([
        {"type": "tool", "name": "search", "arguments": {"query": "房源"},
         "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        {"type": "final", "answer": "房源A"},
    ]))
    tool_step = [s for s in trace.steps if s.kind == "tool"][0]
    assert tool_step.tool_name == "search"
    assert tool_step.arguments == {"query": "房源"}
    assert tool_step.status == StepStatus.OK
    assert trace.token_usage.total == 15
    assert trace.cost > 0
    assert trace.tool_call_count == 1
    assert trace.answer == "房源A"


def test_harness_mock_and_fault_injection():
    harness = Harness(TOOLS)
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    # 故障注入：search 超时
    case = TestCase(task_id="t", query="q", tool_mocks={"search": {"timeout": True}})
    trace = harness.run("q", cfg, case, _scripted([
        {"type": "tool", "name": "search", "arguments": {"query": "x"}},
    ]))
    step = [s for s in trace.steps if s.kind == "tool"][0]
    assert step.status == StepStatus.ERROR
    assert step.error and "timed out" in step.error
    # mock 结果
    case2 = TestCase(task_id="t2", query="q", tool_mocks={"search": {"result": {"items": ["X"]}}})
    trace2 = harness.run("q", cfg, case2, _scripted([
        {"type": "tool", "name": "search", "arguments": {"query": "x"}},
    ]))
    assert trace2.steps[0].result == {"items": ["X"]}


def test_invalid_arguments_flagged():
    harness = Harness(TOOLS)
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="q")
    trace = harness.run("q", cfg, case, _scripted([
        {"type": "tool", "name": "search", "arguments": {"query": ""}},
    ]))
    assert trace.steps[0].status == StepStatus.INVALID_ARGS


def test_judge_deterministic_assertions():
    harness = Harness(TOOLS)
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="q", assertions=[
        Assertion(type="answer_contains", value="房源A"),
        Assertion(type="tool_called", tool_name="search"),
        Assertion(type="tool_not_called", tool_name="compute"),
    ])
    trace = harness.run("q", cfg, case, _scripted([
        {"type": "tool", "name": "search", "arguments": {"query": "x"}},
        {"type": "final", "answer": "找到房源A"},
    ]))
    results = evaluate_assertions(trace, case)
    assert all(results.values())


def test_run_suite_statistics():
    harness = Harness(TOOLS)
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    suite = TestSuite(suite_id="s", cases=[
        TestCase(task_id="ok", query="q", assertions=[
            Assertion(type="answer_contains", value="房源A")]),
        TestCase(task_id="bad", query="q", assertions=[
            Assertion(type="answer_contains", value="房源A")]),
    ])

    def factory(case):
        if case.task_id == "ok":
            return _scripted([{"type": "tool", "name": "search", "arguments": {"query": "x"}},
                              {"type": "final", "answer": "房源A"}])
        return _scripted([{"type": "final", "answer": "没有"}])

    report = run_suite(harness, cfg, suite, factory)
    assert report.total == 2
    assert report.passed == 1
    assert report.success_rate == 0.5
    assert report.avg_tool_calls == 0.5
    assert report.failure_distribution.get("reasoning") == 1
