# AgentLab API

本地原型服务（无鉴权）。评测默认使用内置脚本化 planner，开箱即可运行；注入
`planner_factory` 可定制行为，设置 `AGENTLAB_USE_LLM=1` 则改用已注册模型 /
`LLM_API_KEY`、`LLM_BASE_URL` 构建真实 LLM planner，`AGENTLAB_USE_JUDGE=1`
额外启用 LLM-as-a-Judge 语义复核。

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

## 自评测 / 仪表盘

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/self-eval` | 平台自评测（归因/回放/门禁） |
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
```
