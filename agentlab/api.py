"""AgentLab 本地 HTTP 服务与评测仪表盘数据接口。

提供配置版本管理、模型接入、测试集管理、评测运行、A/B 对比、回归门禁、执行轨迹
回放与仪表盘的 REST 接口。评测运行依赖一个 ``planner_factory(test_case) -> planner``
（离线用脚本化 planner，真实运行用 LLM planner），由 ``create_app`` 注入。

配置/测试集/评测报告/执行轨迹默认持久化到 ``agentlab_state.json``（可通过
``data_file`` 覆盖），服务重启后真实评测数据仍然可用。使用
``python -m agentlab.api`` 启动时会自动用演示数据做一次真实评测作为初始数据。

单机、JSON/SQLite 原型：无多租户与鉴权，不可公网部署。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import demo
from . import evaluation as self_eval
from .compare import compare
from .configs import ConfigRegistry, ModelSpec, version_key as _version_key
from .evaluate import run_suite
from .gate import gate
from .harness import Harness, llm_planner, scripted_planner_factory
from .judge import LLMJudge
from .models import AgentConfig, TestSuite, Thresholds
from .store import StateStore

DEFAULT_DATA_FILE = "agentlab_state.json"


class ModelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=40)
    model: str = Field(min_length=1, max_length=80)
    base_url: str | None = None
    api_key: str = ""
    provider: str = "openai-compatible"


class EvalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)


class GateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)
    baseline_version: str | None = None
    thresholds: Thresholds = Field(default_factory=Thresholds)


class CompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_a: str = Field(min_length=1)
    version_b: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)


def _dashboard_from_reports(reports: dict[str, dict[str, dict]]) -> dict:
    """从持久化的真实评测报告生成仪表盘数据。

    选择"报告最多的测试集"作为主视图（版本数相同时取最高版本者），汇总其各版本
    的成功率 / 延迟 / 工具调用与最新版本的失败分布。
    """
    def primary_suite() -> str:
        return max(reports.keys(),
                   key=lambda s: (len(reports[s]),
                                  _version_key(max(reports[s], key=_version_key))))

    suite_id = primary_suite()
    suite_reports = reports[suite_id]
    ordered = sorted(suite_reports, key=_version_key)
    latest = suite_reports[ordered[-1]]
    # 失败分布汇总该测试集下所有版本，反映整体根因构成（而非单一版本）。
    aggregated: dict[str, int] = {}
    for report in suite_reports.values():
        for kind, count in (report.get("failure_distribution") or {}).items():
            aggregated[kind] = aggregated.get(kind, 0) + count
    return {
        "suite_id": suite_id,
        "summary": {
            "success_rate": latest.get("success_rate", 0.0),
            "avg_latency_ms": latest.get("avg_latency_ms", 0.0),
            "avg_tool_calls": latest.get("avg_tool_calls", 0.0),
        },
        "versions": [
            {"version": v,
             "success_rate": suite_reports[v].get("success_rate", 0.0),
             "avg_latency_ms": suite_reports[v].get("avg_latency_ms", 0.0),
             "avg_tool_calls": suite_reports[v].get("avg_tool_calls", 0.0)}
            for v in ordered
        ],
        "failure_distribution": demo.failure_percent(aggregated),
    }


def create_app(planner_factory: Callable | None = None, harness: Harness | None = None,
               registry: ConfigRegistry | None = None,
               data_file: str | os.PathLike | None = None,
               seed_demo: bool = False, use_llm: bool = False, use_judge: bool = False):
    """构建 FastAPI 应用。

    ``data_file``：持久化文件路径（None 表示纯内存，测试用）。
    ``seed_demo``：首次启动（状态为空）时用演示数据跑一次真实评测作为初始数据。
    ``use_llm``：用已注册模型 / 环境变量构建真实 LLM planner；否则用默认脚本化
    planner，使评测 / A-B / 门禁开箱即用（无需密钥）。
    ``use_judge``：在确定性断言之外启用 LLM-as-a-Judge 语义复核。
    """
    store = StateStore(data_file)
    registry = registry or ConfigRegistry()
    harness = harness or Harness(demo.demo_tools())
    if store.configs or store.models:
        registry.restore(
            {v: AgentConfig(**c) for v, c in store.configs.items()},
            {n: ModelSpec(**m) for n, m in store.models.items()},
        )
    suites: dict[str, TestSuite] = {k: TestSuite(**v) for k, v in store.suites.items()}
    traces: dict[str, dict] = store.traces
    reports: dict[str, dict[str, dict]] = store.reports
    _dashboard_cache: dict | None = None

    def _persist() -> None:
        store._data["configs"] = {c.version: c.model_dump() for c in registry.list_configs()}
        store._data["models"] = {m.name: m.__dict__ for m in registry.list_models()}
        store._data["suites"] = {k: v.model_dump() for k, v in suites.items()}
        # reports / traces 已是底层 dict 的直接引用，原地读写即可。
        store.persist()

    def _trace_sink(trace):
        traces[trace.run_id] = trace.model_dump()

    def _purge_version(version: str) -> None:
        """删除配置版本时同步清理其历史报告与轨迹，避免仪表盘出现幽灵数据。"""
        for sid in list(reports):
            reports[sid].pop(version, None)
            if not reports[sid]:
                reports.pop(sid, None)
        for rid, trace in list(traces.items()):
            if trace.get("agent_version") == version:
                del traces[rid]

    def _purge_suite(suite_id: str) -> None:
        """删除测试集时清理其报告，以及该测试集任务的轨迹。"""
        reports.pop(suite_id, None)
        task_ids = {c.task_id for c in suites[suite_id].cases} if suite_id in suites else set()
        if task_ids:
            for rid, trace in list(traces.items()):
                if trace.get("task_id") in task_ids:
                    del traces[rid]

    def _get_suite(suite_id: str) -> TestSuite:
        if suite_id not in suites:
            raise KeyError(suite_id)
        return suites[suite_id]

    def _llm_client_for(cfg):
        """按配置版本解析模型端点：优先注册表，其次环境变量。"""
        from agent_core.gateway import OpenAICompatibleClient
        spec = None
        for model in registry.list_models():
            if model.model == cfg.model or model.name == cfg.model:
                spec = model
                break
        if spec is not None:
            return OpenAICompatibleClient(model=spec.model, api_key=spec.api_key,
                                          base_url=spec.base_url, provider=spec.provider)
        return OpenAICompatibleClient(
            model=cfg.model,
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("LLM_BASE_URL"),
        )

    def _run(version: str, suite_id: str):
        cfg = registry.get_config(version)
        suite = _get_suite(suite_id)
        factory = planner_factory
        if factory is None:
            factory = (lambda case: llm_planner(_llm_client_for(cfg), cfg.system_prompt)) if use_llm \
                else scripted_planner_factory
        judge = LLMJudge(_llm_client_for(cfg)) if use_judge else None
        report = run_suite(harness, cfg, suite, factory, _trace_sink, judge)
        reports.setdefault(suite_id, {})[version] = report.model_dump()
        _persist()
        return report

    app = FastAPI(title="AgentLab 智能体执行轨迹回放与可靠性评测平台")
    app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")

    # ---- 首次启动：用演示数据做一次真实评测（可选） ----
    if seed_demo and store.is_empty():
        demo_reports, versions, suite = demo.build_demo_reports(harness, _trace_sink)
        for cfg in versions:
            registry.save_config(cfg)
        suites[suite.suite_id] = suite
        for v, r in demo_reports.items():
            reports.setdefault(suite.suite_id, {})[v] = r.model_dump()
        _persist()

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).with_name("index.html"))

    # ---- 配置版本 ----
    @app.post("/api/v1/configs")
    def save_config(cfg: AgentConfig):
        saved = registry.save_config(cfg).model_dump()
        _persist()
        return saved

    @app.get("/api/v1/configs")
    def list_configs():
        return [c.model_dump() for c in registry.list_configs()]

    @app.get("/api/v1/configs/{version}")
    def get_config(version: str):
        try:
            return registry.get_config(version).model_dump()
        except KeyError:
            raise HTTPException(404, "config not found")

    @app.delete("/api/v1/configs/{version}")
    def delete_config(version: str):
        if not registry.delete_config(version):
            raise HTTPException(404, "config not found")
        _purge_version(version)
        _persist()
        return {"deleted": version}

    # ---- 模型 ----
    @app.post("/api/v1/models")
    def register_model(m: ModelIn):
        spec = registry.register_model(ModelSpec(**m.model_dump()))
        _persist()
        return spec.__dict__

    @app.get("/api/v1/models")
    def list_models():
        return [m.__dict__ for m in registry.list_models()]

    @app.delete("/api/v1/models/{name}")
    def delete_model(name: str):
        if not registry.delete_model(name):
            raise HTTPException(404, "model not found")
        _persist()
        return {"deleted": name}

    # ---- 测试集 ----
    @app.post("/api/v1/suites")
    def save_suite(suite: TestSuite):
        suites[suite.suite_id] = suite
        _persist()
        return suite.model_dump()

    @app.get("/api/v1/suites")
    def list_suites():
        return [s.model_dump() for s in suites.values()]

    @app.get("/api/v1/suites/{suite_id}")
    def get_suite(suite_id: str):
        try:
            return _get_suite(suite_id).model_dump()
        except KeyError:
            raise HTTPException(404, "suite not found")

    @app.delete("/api/v1/suites/{suite_id}")
    def delete_suite(suite_id: str):
        if suite_id not in suites:
            raise HTTPException(404, "suite not found")
        _purge_suite(suite_id)
        del suites[suite_id]
        _persist()
        return {"deleted": suite_id}

    # ---- 评测 / 对比 / 门禁 ----
    @app.post("/api/v1/eval")
    def run_eval(req: EvalIn):
        return _run(req.version, req.suite_id).model_dump()

    @app.post("/api/v1/compare")
    def run_compare(req: CompareIn):
        a = _run(req.version_a, req.suite_id)
        b = _run(req.version_b, req.suite_id)
        return compare(a, b)

    @app.post("/api/v1/gate")
    def run_gate(req: GateIn):
        report = _run(req.version, req.suite_id)
        baseline = None
        if req.baseline_version:
            baseline = _run(req.baseline_version, req.suite_id)
        return gate(report, req.thresholds, baseline)

    # ---- 轨迹回放 / 自评测 / 仪表盘 ----
    @app.get("/api/v1/traces")
    def list_traces(version: str | None = Query(default=None),
                    status: str | None = Query(default=None)):
        items = list(traces.values())
        if version:
            items = [t for t in items if t.get("agent_version") == version]
        if status:
            items = [t for t in items if t.get("status") == status]
        return items

    @app.get("/api/v1/traces/{run_id}")
    def get_trace(run_id: str):
        if run_id not in traces:
            raise HTTPException(404, "trace not found")
        return traces[run_id]

    @app.get("/api/v1/self-eval")
    def self_evaluate():
        return self_eval.evaluate()

    @app.get("/api/v1/dashboard")
    def dashboard():
        nonlocal _dashboard_cache
        if reports:
            return _dashboard_from_reports(reports)
        if _dashboard_cache is None:
            demo_reports, versions, _ = demo.build_demo_reports(harness, None)
            _dashboard_cache = demo.demo_dashboard(demo_reports, versions)
        return _dashboard_cache

    return app


def main():
    """真实可用的本地服务入口：持久化 + 首次启动自动播种演示评测数据。"""
    import uvicorn

    data_file = os.environ.get("AGENTLAB_DATA_FILE", DEFAULT_DATA_FILE)
    host = os.environ.get("AGENTLAB_HOST", "0.0.0.0")
    port = int(os.environ.get("AGENTLAB_PORT", "8000"))
    use_llm = os.environ.get("AGENTLAB_USE_LLM", "").lower() in ("1", "true", "yes")
    use_judge = os.environ.get("AGENTLAB_USE_JUDGE", "").lower() in ("1", "true", "yes")
    app = create_app(seed_demo=True, data_file=data_file, use_llm=use_llm, use_judge=use_judge)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
