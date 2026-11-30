"""回归测试：覆盖演示数据可信度、删除级联、模型接入、持久化、异步 LLM 链路与裁判层。"""
from __future__ import annotations

from fastapi.testclient import TestClient

from agent_core.gateway import LLMResult, ToolCall
from agentlab import demo
from agentlab.api import create_app
from agentlab.configs import ConfigRegistry
from agentlab.demo import demo_tools
from agentlab.evaluate import run_case
from agentlab.harness import Harness, llm_planner
from agentlab.judge import LLMJudge
from agentlab.models import (AgentConfig, Assertion, TestCase, TestSuite)


def _seed(c, version="v1", suite_id="s1"):
    suite = TestSuite(suite_id=suite_id, cases=[
        TestCase(task_id="t1", query="查房源", required_tools=["search"],
                 assertions=[Assertion(type="answer_contains", value="已完成")]),
    ])
    c.post("/api/v1/suites", json=suite.model_dump())
    c.post("/api/v1/configs", json=AgentConfig(
        version=version, model="deepseek-chat", tools=["search", "compute"]).model_dump())


def test_demo_targets_and_failure_distribution():
    reports, versions, _ = demo.build_demo_reports(Harness(demo_tools()), None)
    rates = {v.version: reports[v.version].success_rate for v in versions}
    assert rates["v0.1"] == 0.4
    assert rates["v0.5"] == 0.9  # 不再是 100%，失败分布非空
    assert all(0 < rates[v.version] < 1 for v in versions)
    pie = demo.demo_dashboard(reports, versions)["failure_distribution"]
    assert sum(item["value"] for item in pie) == 100
    assert len(pie) >= 4


def test_delete_cascades_reports_and_traces():
    with TestClient(create_app()) as c:
        _seed(c)
        c.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"})
        assert len(c.get("/api/v1/traces").json()) == 1
        c.delete("/api/v1/configs/v1")
        c.delete("/api/v1/suites/s1")
        assert c.get("/api/v1/traces").json() == []
        assert c.get("/api/v1/configs").json() == []
        assert c.get("/api/v1/suites").json() == []


def test_model_api_crud():
    with TestClient(create_app()) as c:
        c.post("/api/v1/models", json={"name": "ds", "model": "deepseek-chat",
                                       "base_url": "https://api.deepseek.com"})
        assert [m["name"] for m in c.get("/api/v1/models").json()] == ["ds"]
        assert c.delete("/api/v1/models/ds").json() == {"deleted": "ds"}
        assert c.get("/api/v1/models").json() == []


def test_compare_api_and_static_assets():
    with TestClient(create_app()) as c:
        _seed(c, "v1")
        _seed(c, "v2", "s2")
        result = c.post("/api/v1/compare", json={
            "version_a": "v1", "version_b": "v2", "suite_id": "s1"}).json()
        assert result["a_version"] == "v1"
        assert "verdict" in result
        assert c.get("/").status_code == 200
        assert c.get("/static/vue.global.prod.js").status_code == 200
        assert c.get("/static/echarts.min.js").status_code == 200


def test_persistence_across_restart(tmp_path):
    data_file = str(tmp_path / "state.json")
    with TestClient(create_app(data_file=data_file)) as c:
        _seed(c)
        c.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"})
    with TestClient(create_app(data_file=data_file)) as c:
        assert c.get("/api/v1/configs/v1").json()["version"] == "v1"
        assert len(c.get("/api/v1/suites").json()) == 1
        assert len(c.get("/api/v1/traces").json()) == 1
        assert c.get("/api/v1/dashboard").json()["suite_id"] == "s1"


def test_natural_version_sort():
    registry = ConfigRegistry()
    for version in ("v0.2", "v0.10", "v0.9"):
        registry.save_config(AgentConfig(version=version))
    assert [c.version for c in registry.list_configs()] == ["v0.2", "v0.9", "v0.10"]


class _FakeClient:
    """两轮返回：先工具调用，再最终答案；usage 用于验证成本统计。"""

    async def chat(self, messages, tools):
        if any(m.get("role") == "tool" for m in messages):
            return LLMResult(final_text="找到房源A",
                             usage={"prompt_tokens": 30, "completion_tokens": 10})
        return LLMResult(tool_calls=[ToolCall(id="1", name="search",
                                              arguments={"query": "房源"})],
                         usage={"prompt_tokens": 40, "completion_tokens": 12})


def test_async_llm_planner_sync_bridge_and_usage():
    import asyncio

    cfg = AgentConfig(version="llm", model="deepseek-chat", max_steps=5, tools=["search"])
    case = TestCase(task_id="t", query="查房源")
    planner = llm_planner(_FakeClient(), "你是助手")
    harness = Harness(demo_tools())

    trace = asyncio.run(harness.run_async("查房源", cfg, case, planner))
    assert trace.status == "SUCCESS" and trace.answer == "找到房源A"
    assert trace.token_usage.total == 92 and trace.cost > 0
    assert [step.kind for step in trace.steps] == ["tool", "final"]

    bridged = harness.run("查房源", cfg, case, planner)
    assert bridged.answer == trace.answer
    assert bridged.token_usage.total == trace.token_usage.total


def test_llm_judge_second_layer():
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="查房源",
                    assertions=[Assertion(type="answer_contains", value="房源A")])

    def planner(state, specs):
        if state["steps"] == 0:
            return {"type": "tool", "name": "search", "arguments": {"query": "房源"}}
        return {"type": "final", "answer": "找到房源A"}

    harness = Harness(demo_tools())
    accepted = run_case(harness, cfg, case, planner, judge=LLMJudge())
    assert accepted.passed and accepted.assertions["llm_judge"] is True

    class RejectingJudge(LLMJudge):
        def judge_sync(self, query, answer, reference=""):
            return {"score": 0.1, "passed": False, "rationale": "语义不完整"}

    rejected = run_case(harness, cfg, case, planner, judge=RejectingJudge())
    assert not rejected.passed and rejected.failure.value == "reasoning"


def test_failure_attribution_written_back_to_trace():
    """评测结论（失败类型/断言）必须随轨迹持久化，回放页才不会全显成功。"""
    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="查房源并计算",
                    required_tools=["search", "compute"],
                    assertions=[Assertion(type="answer_contains", value="42")])

    def planner(state, specs):
        if state["steps"] == 0:
            return {"type": "tool", "name": "search", "arguments": {"query": "房源"}}
        return {"type": "final", "answer": "没有结果"}

    captured = []
    run_case(Harness(demo_tools()), cfg, case, planner, trace_sink=captured.append)
    assert len(captured) == 1
    trace = captured[0]
    assert trace.failure.value == "planning"       # 缺少 compute
    assert trace.status == "FAILED"
    assert trace.assertions and all(isinstance(v, bool) for v in trace.assertions.values())


def test_trace_replay_roundtrip():
    """历史轨迹固化的工具响应可在离线环境逐步骤复现执行路径。"""
    from agentlab.replay import replay_trace

    cfg = AgentConfig(version="v1", model="deepseek-chat", max_steps=5)
    case = TestCase(task_id="t", query="查房源",
                    tool_mocks={"search": [{"result": {"items": ["房源A"]}},
                                           {"result": {"items": ["房源B"]}}]})

    def planner(state, specs):
        idx = state["steps"]
        if idx < 2:
            return {"type": "tool", "name": "search", "arguments": {"query": f"q{idx}"}}
        return {"type": "final", "answer": "完成"}

    harness = Harness(demo_tools())
    original = harness.run("查房源", cfg, case, planner)
    result, replayed = replay_trace(original, harness, cfg)
    assert result["reproducible"] is True
    assert result["tool_responses_recorded"] == 2   # 两次不同响应都被记录
    assert all(s["match"] for s in result["steps"])
    assert replayed.run_id != original.run_id


def test_replay_api_endpoint():
    """POST /api/v1/replay 可回放已持久化轨迹；不存在的 run_id 返回 404。"""
    with TestClient(create_app(seed_demo=True)) as c:
        traces = c.get("/api/v1/traces").json()
        assert traces
        rid = traces[0]["run_id"]
        r = c.post("/api/v1/replay", json={"run_id": rid})
        assert r.status_code == 200
        body = r.json()
        assert body["run_id"] == rid
        assert body["reproducible"] is True
        assert "steps" in body and body["steps"]
        # 重放轨迹已入库
        assert c.get(f"/api/v1/traces/{body['replay_run_id']}").status_code == 200
        assert c.post("/api/v1/replay", json={"run_id": "missing"}).status_code == 404


def test_eval_endpoints_404_on_missing_resources():
    """配置/测试集不存在时应返回 404，而非未捕获 KeyError 导致的 500。"""
    with TestClient(create_app()) as c:
        assert c.post("/api/v1/eval",
                      json={"version": "nope", "suite_id": "nope"}).status_code == 404
        assert c.post("/api/v1/gate",
                      json={"version": "nope", "suite_id": "nope"}).status_code == 404
        assert c.post("/api/v1/compare",
                      json={"version_a": "nope", "version_b": "nope",
                            "suite_id": "nope"}).status_code == 404


def test_sql_backend_persists_across_restart(tmp_path):
    """SQLite DSN 后端：配置/测试集/评测报告/轨迹在服务重启后真实可恢复。"""
    from agentlab.models import AgentConfig, Assertion, TestCase, TestSuite

    db = str(tmp_path / "state.db")
    with TestClient(create_app(db_dsn=f"sqlite:///{db}")) as c1:
        c1.post("/api/v1/configs", json=AgentConfig(version="v1", model="gpt-4o").model_dump())
        c1.post("/api/v1/suites", json=TestSuite(suite_id="s1", cases=[
            TestCase(task_id="t1", query="q",
                     assertions=[Assertion(type="answer_contains", value="A")])
        ]).model_dump())
        c1.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"})
    with TestClient(create_app(db_dsn=f"sqlite:///{db}")) as c2:
        assert len(c2.get("/api/v1/configs").json()) == 1
        assert len(c2.get("/api/v1/traces").json()) == 1
        assert 0 <= c2.get("/api/v1/dashboard").json()["summary"]["success_rate"] <= 1


def test_api_key_auth_guards_only_api_routes():
    """配置 API Key 后 /api/v1/* 返回 401，首页与静态资源放行。"""
    with TestClient(create_app(api_key="s3cret,other")) as c:
        assert c.get("/api/v1/configs").status_code == 401
        assert c.get("/api/v1/configs", headers={"X-API-Key": "bad"}).status_code == 401
        assert c.get("/api/v1/configs", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/v1/models", params={"api_key": "other"}).status_code == 200
        assert c.get("/").status_code == 200


def test_cost_summary_uses_real_token_usage(monkeypatch):
    """成本端点从真实轨迹 token 用量聚合，并反映定价覆盖来源。"""
    monkeypatch.setenv("AGENTLAB_PRICING_JSON", '{"gpt-4o": [2.0, 8.0]}')
    from agentlab.models import AgentConfig, Assertion, TestCase, TestSuite

    with TestClient(create_app()) as c:
        c.post("/api/v1/configs", json=AgentConfig(version="v1", model="gpt-4o").model_dump())
        c.post("/api/v1/suites", json=TestSuite(suite_id="s1", cases=[
            TestCase(task_id="t1", query="q",
                     assertions=[Assertion(type="answer_contains", value="A")])
        ]).model_dump())
        c.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"})
        body = c.get("/api/v1/costs").json()
    assert body["pricing_source"] == "AGENTLAB_PRICING_JSON"
    assert body["total_cost"] > 0
    assert body["items"][0]["total_tokens"] > 0
    # 覆盖表把 gpt-4o 定价设为 [2,8]/百万 → 60 prompt + 27 completion
    expected = round(60 / 1e6 * 2.0 + 27 / 1e6 * 8.0, 6)
    assert body["items"][0]["cost_at_current_pricing"] == expected
