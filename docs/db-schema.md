# AgentLab 存储设计

原型使用内存 + SQLite，接口预留 PostgreSQL/Redis 替换。核心实体均为 Pydantic
模型，可直接序列化为 JSON 持久化。

## 核心实体

### Trace（执行轨迹）

```
run_id           一次执行的唯一标识
task_id / agent_version / model
query            任务输入
steps[]          轨迹步骤（TraceStep）
status           SUCCESS | FAILED | ERROR | BUDGET_EXHAUSTED
answer           最终答案
token_usage      {prompt_tokens, completion_tokens}
cost             成本（元，确定性：token × 单价）
total_latency_ms 总时延
failure          失败类型（八种之一或 none）
failure_reason   归因说明
```

### TraceStep（轨迹步骤）

```
step             序号
kind             planner | tool | final
tool_name / arguments / result / error
latency_ms / status（OK | ERROR | INVALID_ARGS | UNKNOWN_TOOL）
```

### AgentConfig（配置版本）

```
version, system_prompt, model, max_steps, tools[], metadata
```

### TestCase / TestSuite（测试用例/集）

```
task_id, name, query, assertions[], required_tools[],
relevant_tools[], forbidden_tools[], expected_failure, tool_mocks{}
```

### EvalReport（评测报告）

```
agent_version, suite_id, total, passed, success_rate,
avg_latency_ms, avg_tool_calls, total_cost, total_tokens,
failure_distribution{}, cases[]
```

## 存储介质

AgentLab 的评测数据（配置/模型/测试集/报告/轨迹）通过可插拔后端持久化，
由 `AGENTLAB_DB_DSN`（或 `create_app(db_dsn=...)`）选择：

| DSN | 后端 | 说明 |
| --- | --- | --- |
| 未设置 | JSON 文件 | `agentlab_state.json`，默认、零依赖 |
| `sqlite:///path` | SQLite | 规范化关系表，本地推荐 |
| `postgresql://...` | PostgreSQL | 需 `psycopg[binary]` |

关系后端 `agentlab/sqlstore.py` 的 `SQLStateStore` 使用以下规范化表，写入为
单事务 UPSERT，读取在启动时载入内存镜像：

| 表 | 主键 | 内容 |
| --- | --- | --- |
| `configs` | `key` | AgentConfig（版本 → JSON） |
| `models` | `key` | ModelSpec（名称 → JSON） |
| `suites` | `key` | TestSuite（ID → JSON） |
| `reports` | `(suite_id, version)` | EvalReport JSON |
| `traces` | `key` | Trace（run_id → JSON） |

`SQLStateStore` 与 `agentlab/store.py` 的 `StateStore` 接口完全一致，
`create_app` 无需感知底层实现。

`agent_core/storage.py` 提供 SQLite 与 PostgreSQL 的统一连接适配；
`agent_core/postgres.py` 的 `PostgresStore` 是与 `Store` 接口兼容的 PostgreSQL
实现（save/load/span/traces），可直接传给 `Runtime` / `LangGraphRuntime` 做迁移。
