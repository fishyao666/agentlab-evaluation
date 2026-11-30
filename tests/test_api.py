from fastapi.testclient import TestClient

from agentlab.api import create_app
from agentlab.models import AgentConfig, Assertion, TestCase, TestSuite


def _success_factory(case):
    def planner(state, tool_specs):
        if state["steps"] == 0:
            return {"type": "tool", "name": "search", "arguments": {"query": case.query}}
        return {"type": "final", "answer": "房源A"}
    return planner


def _make_client():
    return TestClient(create_app(planner_factory=_success_factory))


def _seed_suite(c):
    suite = TestSuite(suite_id="s1", cases=[
        TestCase(task_id="t1", query="查房源", required_tools=["search"],
                 assertions=[Assertion(type="answer_contains", value="房源A")]),
    ])
    c.post("/api/v1/suites", json=suite.model_dump())
    c.post("/api/v1/configs", json=AgentConfig(version="v1", model="deepseek-chat",
                                               tools=["search", "compute"]).model_dump())


def test_dashboard_returns_real_evaluated_data():
    with _make_client() as c:
        data = c.get("/api/v1/dashboard").json()
        assert 0 <= data["summary"]["success_rate"] <= 1
        assert len(data["versions"]) == 5
        assert sum(x["value"] for x in data["failure_distribution"]) == 100


def test_delete_config_and_suite():
    with _make_client() as c:
        _seed_suite(c)
        assert c.delete("/api/v1/configs/v1").json() == {"deleted": "v1"}
        assert c.delete("/api/v1/suites/s1").json() == {"deleted": "s1"}
        assert c.get("/api/v1/configs").json() == []
        assert c.get("/api/v1/suites").json() == []


def test_trace_replay_endpoint():
    with _make_client() as c:
        _seed_suite(c)
        c.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"})
        traces = c.get("/api/v1/traces").json()
        assert len(traces) == 1
        run_id = traces[0]["run_id"]
        single = c.get(f"/api/v1/traces/{run_id}").json()
        assert single["task_id"] == "t1"
        assert any(s["kind"] == "tool" for s in single["steps"])


def test_self_eval_endpoint():
    with _make_client() as c:
        data = c.get("/api/v1/self-eval").json()
        assert data["overall_pass_rate"] == 1.0


def test_config_and_suite_and_eval_flow():
    with _make_client() as c:
        _seed_suite(c)
        assert c.get("/api/v1/configs/v1").json()["version"] == "v1"
        assert len(c.get("/api/v1/suites").json()) == 1
        report = c.post("/api/v1/eval", json={"version": "v1", "suite_id": "s1"}).json()
        assert report["success_rate"] == 1.0
        assert report["total"] == 1


def test_gate_endpoint():
    with _make_client() as c:
        _seed_suite(c)
        result = c.post("/api/v1/gate", json={
            "version": "v1", "suite_id": "s1",
            "thresholds": {"min_success_rate": 0.85}}).json()
        assert result["passed"] is True


def test_home_page_serves_frontend():
    with _make_client() as c:
        page = c.get("/")
        assert page.status_code == 200
        assert "AgentLab" in page.text
        assert "echarts" in page.text
