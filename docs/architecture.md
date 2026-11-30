# AgentLab 架构

## 分层

```
┌─────────────────────────────────────────────────────────────┐
│  前端（Vue3 + ECharts）index.html · 评测仪表盘               │
├─────────────────────────────────────────────────────────────┤
│  API 层  api.py · FastAPI · 配置/测试集/评测/对比/门禁/仪表盘 │
├─────────────────────────────────────────────────────────────┤
│  评测域  agentlab/                                          │
│    evaluate.py    批量评测 + 成功率/成本统计                 │
│    compare.py     A/B 对比        gate.py   回归门禁         │
│    judge.py       断言+LLM裁判     failures.py 失败归因       │
│    harness.py     执行 Harness + 轨迹采集 + Mock/故障注入     │
│    configs.py     配置版本 + 模型注册                         │
│    models.py      轨迹/用例/报告数据模型                      │
├─────────────────────────────────────────────────────────────┤
│  复用框架  agent_core/                                      │
│    runtime.py / llm.py       本地 Runtime 与 ChatPlanner     │
│    gateway.py                多模型 LLM 网关                 │
│    graph.py / graph_runtime.py  LangGraph 编排 + checkpoint   │
│    tracing.py                OpenTelemetry 追踪               │
│    storage.py                SQLite/PostgreSQL 连接适配        │
└─────────────────────────────────────────────────────────────┘
```

## 核心流程

1. **配置版本**：`AgentConfig`（system_prompt / model / max_steps / tools）按 `version`
   保存到 `ConfigRegistry`，评测按版本复现。
2. **执行与轨迹采集**：`Harness.run` 驱动 planner（脚本化或 LLM）逐轮决策，把每一次
   planner 决策与每一次工具调用（参数、响应、耗时、状态）记录为 `TraceStep`，经
   `MockLayer` 做工具 Mock/故障注入。
3. **断言与归因**：`judge.evaluate_assertions` 对轨迹做确定性断言；断言失败时
   `failures.classify` 依据轨迹特征定位八种根因之一。
4. **汇总与对比**：`evaluate.run_suite` 生成 `EvalReport`（成功率/延迟/工具调用/成本/
   失败分布）；`compare` 做 A/B 对比，`gate` 应用阈值与回归门禁。
5. **可选第二层评价**：启用 `AGENTLAB_USE_JUDGE` 后，确定性断言通过的答案由
   `judge.LLMJudge` 做语义复核，不通过则归因为 Reasoning Error。
6. **真实 LLM 运行**：启用 `AGENTLAB_USE_LLM` 时，`api._run` 用已注册模型构建
   `llm_planner`（异步），`Harness.run` 自动桥接到 `run_async` 并透传 token usage
   用于成本统计。默认启动则用脚本化 planner，无需密钥。

## 可复现性设计

- 脚本化 planner 返回确定性 action 序列，隔离真实 LLM 的非确定性。
- `MockLayer` 以 `{"result"|"error"|"timeout"}` 注入确定性工具行为。
- 金额/成本为确定性算术（token × 单价表）。
- 同一输入同一轨迹（仅 run_id 与时延不同），由 `evaluation.metric_replay_determinism` 验证。

## 失败归因决策树

优先级从高到低：循环/预算耗尽（Termination）→ 工具异常（Execution）→ 参数错误
（Argument）→ 选错工具（Tool Selection）→ 检索空（Retrieval）→ 状态丢失（State）
→ 遗漏步骤（Planning）→ 结论错误（Reasoning）。
