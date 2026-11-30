from agentlab.compare import compare
from agentlab.configs import ConfigRegistry, ModelSpec
from agentlab.gate import gate
from agentlab.models import AgentConfig, EvalReport, Thresholds


def _report(version, rate):
    return EvalReport(agent_version=version, suite_id="s", total=10, passed=int(rate * 10),
                      success_rate=rate, avg_latency_ms=3000, avg_tool_calls=5,
                      total_cost=1.0, total_tokens=1000)


def test_compare_detects_improvement():
    a, b = _report("v2", 0.9), _report("v1", 0.7)
    result = compare(a, b)
    assert result["verdict"] == "improved"
    assert result["success_rate"]["delta"] == 0.2


def test_compare_detects_efficiency_improvement():
    a = _report("v2", 0.9)
    b = _report("v1", 0.9)
    b = b.model_copy(update={"total_cost": 2.0, "avg_latency_ms": 5000})
    result = compare(a, b)
    assert result["verdict"] == "improved_efficiency"


def test_gate_thresholds_and_regression():
    th = Thresholds(min_success_rate=0.85)
    assert gate(_report("v1", 0.9), th)["passed"] is True
    assert gate(_report("v1", 0.7), th)["passed"] is False
    # 回归：新版本低于基线被拦截
    blocked = gate(_report("v2", 0.8), th, baseline=_report("v1", 0.9))
    assert blocked["passed"] is False
    assert blocked["checks"]["no_regression_vs_baseline"] is False


def test_config_registry_versions_and_models():
    reg = ConfigRegistry()
    reg.save_config(AgentConfig(version="v0.1", model="deepseek-chat"))
    reg.save_config(AgentConfig(version="v0.2", model="deepseek-chat"))
    assert [c.version for c in reg.list_configs()] == ["v0.1", "v0.2"]
    assert reg.active().version == "v0.1"
    assert reg.set_active("v0.2").version == "v0.2"
    reg.register_model(ModelSpec(name="deepseek", model="deepseek-chat"))
    assert reg.get_model("deepseek").model == "deepseek-chat"
