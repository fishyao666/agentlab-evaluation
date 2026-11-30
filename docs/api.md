# AgentLab API

评测默认使用内置脚本化 planner，开箱即可运行；注入
`planner_factory` 可定制行为，设置 `AGENTLAB_USE_LLM=1` 则改用已注册模型 /
`LLM_API_KEY`、`LLM_BASE_URL` 构建真实 LLM planner，`AGENTLAB_USE_JUDGE=1`
额外启用 LLM-as-a-Judge 语义复核。

## 鉴权（可选）

默认关闭（便于本地离线评测）。设置环境变量 `AGENTLAB_API_KEY`（多个密钥用逗号
分隔）或 `create_app(api_key=...)` 后，所有 `/api/v1/*` 接口要求在 `X-API-Key`
头（或 `api_key` 查询参数）提供正确密钥，否则返回 401；首页与静态资源放行。

## 持久化后端

默认持久化到 `agentlab_state.json`。设置 `AGENTLAB_DB_DSN` 切换到规范化关系表：

- `sqlite:///agentlab_state.db`：SQLite（零外部依赖，推荐本地使用）。
- `postgresql://user:pass@host/db`：PostgreSQL（需 `pip install 'psycopg[binary]'`）。

`create_app(db_dsn=...)` 可等价注入。关系表结构见 `docs/db-schema.md`。

## 成本统计

成本由真实 token 用量 × 定价计算。定价默认为内置基线，可用
`AGENTLAB_PRICING_JSON='{"gpt-4o":[18.0,54.0],"default":[1.0,3.0]}'` 覆盖为
真实账单价格（单位：元/百万 token，顺序为 prompt/completion）。

## 配置版本

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/configs` | 保存 `AgentConfig` 版本 |
| GET | `/api/v1/configs` | 列出全部版本 |
| GET | `/api/v1/configs/{version}` | 获取某版本 |
| DELETE | `/api/v1/configs/{version}` | 删除版本并清理其报告与轨迹 |

## 模型接入

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/models` | 注册 OpenAI 兼容模型端点 |
| GET | `/api/v1/models` | 列出模型 |
| DELETE | `/api/v1/models/{name}` | 注销模型 |

## 测试集

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/suites` | 保存 `TestSuite` |
| GET | `/api/v1/suites` | 列出测试集 |
| GET | `/api/v1/suites/{suite_id}` | 获取测试集 |
| DELETE | `/api/v1/suites/{suite_id}` | 删除测试集及其报告/轨迹 |

## 评测 / 对比 / 门禁

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/eval` | 运行评测 `{version, suite_id}` → `EvalReport` |
| POST | `/api/v1/compare` | A/B 对比 `{version_a, version_b, suite_id}` |
| POST | `/api/v1/gate` | 门禁 `{version, suite_id, baseline_version?, thresholds?}` |

> 上述端点在配置版本或测试集不存在时返回 **404**（JSON `{"detail": "..."}`）。

## 执行轨迹 / 重放

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/traces` | 轨迹列表，支持 `?version=&status=` 过滤 |
| GET | `/api/v1/traces/{run_id}` | 单条轨迹详情（含步骤、失败归因、断言） |
| POST | `/api/v1/replay` | 重放 `{run_id}` → 逐步骤复现对比 |

`POST /api/v1/replay` 从历史轨迹中提取每个工具按调用顺序记录的响应，构造离线
Mock 环境，用原决策序列重新驱动 Harness，返回：

- `reproducible`：执行路径是否可复现（仅比较决策 + 工具响应，不含评测标签）；
- `steps[]`：每个步骤的原轨迹 / 重放轨迹语义指纹与 `match` 标记；
- `tool_responses_recorded` / `tool_calls_in_trace`：固化响应覆盖率；
- 重放产生的新轨迹会入库（`replay_run_id`），可在轨迹页直接查看。

失败归因与断言结果在评测时写回轨迹，因此 `GET /api/v1/traces` 中失败轨迹的
`status` 为 `FAILED` 且 `failure` 为具体类型，与评测报告的失败分布一致。

## 自评测 / 仪表盘

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/self-eval` | 平台自评测（归因/回放/门禁） |
| GET | `/api/v1/costs` | 按模型聚合真实 token 用量与成本；含定价来源 |
| GET | `/api/v1/dashboard` | 评测仪表盘数据（优先真实报告，无报告时用演示数据） |
| GET | `/` | 仪表盘页面（Vue3 + ECharts） |
| GET | `/static/vue.global.prod.js` | 内置 Vue3（离线可用） |
| GET | `/static/echarts.min.js` | 内置 ECharts（离线可用） |

## 示例

```bash
# 运行评测
curl -X POST localhost:8000/api/v1/eval \
  -H 'Content-Type: application/json' \
  -d '{"version":"v0.3","suite_id":"regression"}'

# 回归门禁（相对 v0.2 基线）
curl -X POST localhost:8000/api/v1/gate \
  -H 'Content-Type: application/json' \
  -d '{"version":"v0.3","suite_id":"regression","baseline_version":"v0.2"}'

# 重放一条历史轨迹，验证执行路径可复现
curl -X POST localhost:8000/api/v1/replay \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"<从 /api/v1/traces 获取>"}'

# 查看真实成本统计（token 用量 × 当前定价）
curl localhost:8000/api/v1/costs

# 启用 SQLite 持久化 + API Key 鉴权启动
AGENTLAB_DB_DSN=sqlite:///agentlab_state.db AGENTLAB_API_KEY=secret \
  python -m uvicorn agentlab.api:app --host 127.0.0.1 --port 8000
```
