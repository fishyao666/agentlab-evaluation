"""执行 Harness：运行一个 Agent 任务并采集完整执行轨迹。

支持两类 planner（同步脚本化 / 异步 LLM）：
- 脚本化 planner：返回确定性的 action 序列，用于离线评测、失败注入与回归测试，
  不依赖真实 LLM；
- LLM planner：由多模型网关包装，用于真实运行（见 :func:`llm_planner`）。

每一次 planner 决策与每一次工具调用（含参数、响应、耗时、状态）都会被记录为
轨迹步骤，并叠加工具 Mock / 故障注入层，实现可复现的工具环境。同步入口
:meth:`Harness.run` 在检测到异步 planner 时会自动桥接到 :meth:`Harness.run_async`，
因此同一套评测域代码可用于离线与真实 LLM 两种运行方式。
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import time
import uuid
from typing import Any, Callable

from agent_core import tracing
from agent_core.runtime import Tool

from .models import (AgentConfig, StepStatus, TestCase, TokenUsage, Trace,
                     TraceStep, model_cost)


class MockLayer:
    """按工具名注入预设响应 / 异常 / 超时，构造可复现的执行环境。

    ``mocks`` 的值既可以是单个 spec（``{"result": ...}``），也可以是 spec 列表：
    列表按同名工具的调用顺序逐个消费，超出部分回退到真实执行。列表形式用于
    轨迹重放——同一工具在一次轨迹中可能被调用多次且每次响应不同。
    """

    def __init__(self, mocks: dict[str, dict[str, Any] | list[dict[str, Any]]]):
        self.mocks = mocks
        self._cursors: dict[str, int] = {}

    @staticmethod
    def _apply(spec: dict[str, Any], tool_name: str, fn: Callable, args: dict) -> Any:
        if spec.get("timeout"):
            raise TimeoutError(f"{tool_name} timed out")
        if "error" in spec:
            raise RuntimeError(spec["error"])
        if "result" in spec:
            return spec["result"]
        return fn(**args)

    def execute(self, tool_name: str, fn: Callable, args: dict) -> Any:
        if tool_name not in self.mocks:
            return fn(**args)
        spec = self.mocks[tool_name]
        if isinstance(spec, list):
            idx = self._cursors.get(tool_name, 0)
            self._cursors[tool_name] = idx + 1
            if idx >= len(spec):
                return fn(**args)
            return self._apply(spec[idx], tool_name, fn, args)
        return self._apply(spec, tool_name, fn, args)


def _empty_usage() -> dict:
    return {"prompt_tokens": 0, "completion_tokens": 0}


def llm_planner(client, system_prompt: str):
    """把 agent_core.gateway 的异步 LLMClient 包装为异步 planner。

    ``Harness.run_async`` 直接 await 它；同步 ``Harness.run`` 检测到协程函数后
    自动桥接。``usage`` 从 ``LLMResult`` 透传，使真实运行也能统计 token 成本。
    """
    async def plan(state, tool_specs):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": state["query"]}]
        for i, rec in enumerate(state.get("history") or []):
            if "arguments" in rec:
                cid = f"call_{i}"
                messages.append({"role": "assistant", "content": None,
                                 "tool_calls": [{"id": cid, "type": "function",
                                                 "function": {"name": rec["tool"],
                                                              "arguments": json.dumps(rec["arguments"], ensure_ascii=False)}}]})
                messages.append({"role": "tool", "tool_call_id": cid,
                                 "content": json.dumps(rec, ensure_ascii=False)})
            else:
                messages.append({"role": "user", "content": "反馈: " + json.dumps(rec, ensure_ascii=False)})
        tools = [{"type": "function", "function": {"name": t.name,
                                                   "description": getattr(t, "description", "") or t.name,
                                                   "parameters": t.schema.model_json_schema()}}
                 for t in tool_specs]
        result = await client.chat(messages, tools)
        usage = getattr(result, "usage", None) or _empty_usage()
        if result.final_text is not None:
            return {"type": "final", "answer": result.final_text, "usage": usage}
        if not result.tool_calls:
            return {"type": "final", "answer": "", "usage": usage}
        call = result.tool_calls[0]
        return {"type": "tool", "name": call.name, "arguments": call.arguments, "usage": usage}

    return plan


def scripted_planner_factory(case: TestCase):
    """默认脚本化 planner：开箱即用的离线冒烟评测（不依赖 LLM 密钥）。

    先调用 ``search``（如果存在），再给出满足用例答案类断言的最终答案，便于直接
    验证评测 / 对比 / 门禁链路是否通畅。用户注入自己的 ``planner_factory`` 即可覆盖。
    """
    equals = next((a.value for a in case.assertions if a.type == "answer_equals"), None)
    contains = [a.value for a in case.assertions
                if a.type == "answer_contains" and a.value]
    if equals is not None:
        answer = equals
    elif contains:
        answer = "；".join(contains)
    else:
        answer = f"已完成：{case.query}"

    def planner(state, tool_specs):
        if state["steps"] == 0 and any(t.name == "search" for t in tool_specs):
            return {"type": "tool", "name": "search", "arguments": {"query": case.query},
                    "usage": {"prompt_tokens": 40, "completion_tokens": 12}}
        return {"type": "final", "answer": answer,
                "usage": {"prompt_tokens": 20, "completion_tokens": 15}}
    return planner


class _Execution:
    """一次执行的共享状态机：同步与异步入口复用同一套步骤处理逻辑。"""

    def __init__(self, harness: "Harness", query: str, agent_config: AgentConfig,
                 test_case: TestCase, rid: str):
        self.harness = harness
        self.config = agent_config
        self.rid = rid
        self.state: dict[str, Any] = {"query": query, "history": [], "steps": 0}
        self.steps: list[TraceStep] = []
        self.usage = TokenUsage()
        self.answer = ""
        self.status = "SUCCESS"
        self.mock = MockLayer(test_case.tool_mocks)
        self.started = time.monotonic()

    def apply_action(self, action: dict) -> bool:
        """处理一次 planner 决策；返回 True 表示执行结束（final / planner 错误）。"""
        usage = action.get("usage") or {}
        self.usage.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.usage.completion_tokens += int(usage.get("completion_tokens", 0))
        self.state["steps"] += 1

        if action.get("type") == "final":
            self.answer = str(action.get("answer", ""))
            self.steps.append(TraceStep(step=len(self.steps), kind="final", result=self.answer))
            return True

        if action.get("type") != "tool" or action.get("name") not in self.harness.tools:
            self.steps.append(TraceStep(step=len(self.steps), kind="planner",
                                        tool_name=str(action.get("name")),
                                        status=StepStatus.UNKNOWN_TOOL,
                                        error="unknown tool or invalid action"))
            self.state["history"].append({"error": "unknown tool or invalid action"})
            return False

        tool = self.harness.tools[action["name"]]
        # 1) 参数校验
        try:
            args = tool.schema.model_validate(action.get("arguments", {})).model_dump(mode="json")
        except Exception:
            self.steps.append(TraceStep(step=len(self.steps), kind="tool", tool_name=tool.name,
                                        arguments=action.get("arguments"),
                                        status=StepStatus.INVALID_ARGS, error="invalid arguments"))
            self.state["history"].append({"tool": tool.name, "error": "invalid arguments"})
            return False

        # 2) 工具执行（经 mock 层）
        started = time.monotonic()
        try:
            result = self.mock.execute(tool.name, tool.execute, args)
            json.dumps(result)
            record = {"tool": tool.name, "arguments": args, "result": result}
            step_status, err = StepStatus.OK, None
        except Exception as exc:
            record = {"tool": tool.name, "arguments": args, "error": str(exc)}
            step_status, err, result = StepStatus.ERROR, str(exc), None
        latency = (time.monotonic() - started) * 1000
        self.steps.append(TraceStep(step=len(self.steps), kind="tool", tool_name=tool.name,
                                    arguments=args, result=result, error=err,
                                    latency_ms=round(latency, 3), status=step_status))
        self.state["history"].append(record)
        return False

    def fail_planner(self) -> None:
        self.steps.append(TraceStep(step=len(self.steps), kind="planner",
                                    error="planner failure", status=StepStatus.ERROR))
        self.status = "ERROR"

    def build_trace(self, query: str, test_case: TestCase) -> Trace:
        total_latency = (time.monotonic() - self.started) * 1000
        cost = model_cost(self.config.model, self.usage.prompt_tokens, self.usage.completion_tokens)
        return Trace(run_id=self.rid, task_id=test_case.task_id,
                     agent_version=self.config.version, model=self.config.model, query=query,
                     steps=self.steps, status=self.status, answer=self.answer,
                     token_usage=self.usage, cost=cost,
                     total_latency_ms=round(total_latency, 3))


class Harness:
    """执行 harness：脚本化 / LLM planner + 轨迹采集 + 工具 Mock/故障注入。"""

    def __init__(self, tools: list[Tool]):
        self.tools: dict[str, Tool] = {t.name: t for t in tools}
        self._tracer = tracing.get_tracer("agentlab.harness")

    def tool_specs(self) -> list[Tool]:
        return list(self.tools.values())

    def run(self, query: str, agent_config: AgentConfig, test_case: TestCase,
            planner: Callable, run_id: str | None = None) -> Trace:
        """同步入口：异步 planner 自动桥接到 ``run_async``。"""
        if inspect.iscoroutinefunction(planner):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self.run_async(query, agent_config, test_case, planner, run_id))
            # 已在事件循环中：放到独立线程，避免嵌套事件循环。
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    lambda: asyncio.run(self.run_async(query, agent_config, test_case, planner, run_id))
                ).result()

        rid = run_id or uuid.uuid4().hex
        execution = _Execution(self, query, agent_config, test_case, rid)
        with self._tracer.start_as_current_span(
                "agentlab.run", attributes={tracing.ATTR_RUN_ID: rid}) as span:
            while execution.state["steps"] < agent_config.max_steps:
                try:
                    action = planner(execution.state, self.tool_specs())
                except Exception:
                    execution.fail_planner()
                    break
                if inspect.isawaitable(action):
                    raise TypeError("异步 planner 请使用 Harness.run_async")
                if execution.apply_action(action):
                    break
            else:
                execution.status = "BUDGET_EXHAUSTED"
            span.set_attribute(tracing.ATTR_AGENT_STATUS, execution.status)
        return execution.build_trace(query, test_case)

    async def run_async(self, query: str, agent_config: AgentConfig, test_case: TestCase,
                        planner: Callable, run_id: str | None = None) -> Trace:
        """异步入口：直接 await LLM planner，供服务端的真实运行链路使用。"""
        rid = run_id or uuid.uuid4().hex
        execution = _Execution(self, query, agent_config, test_case, rid)
        with self._tracer.start_as_current_span(
                "agentlab.run", attributes={tracing.ATTR_RUN_ID: rid}) as span:
            while execution.state["steps"] < agent_config.max_steps:
                try:
                    action = planner(execution.state, self.tool_specs())
                    if inspect.isawaitable(action):
                        action = await action
                except Exception:
                    execution.fail_planner()
                    break
                if execution.apply_action(action):
                    break
            else:
                execution.status = "BUDGET_EXHAUSTED"
            span.set_attribute(tracing.ATTR_AGENT_STATUS, execution.status)
        return execution.build_trace(query, test_case)
