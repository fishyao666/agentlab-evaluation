"""执行轨迹重放（Trace Replay）。

把一条历史轨迹固化为可复现的工具环境：从轨迹中记录的工具响应构造 Mock，
再用原始决策序列驱动 Harness 重跑，逐步骤对比新旧轨迹，验证"同一任务在
相同工具环境下能否复现同一执行路径"。这是 Harness Engineering 中可复现
评测的基本能力，与 ``evaluation.metric_replay_determinism`` 的自评测相互
印证：前者面向单条历史轨迹的回放验证，后者面向平台自身的确定性指标。

重放不访问真实模型 / 工具后端：工具响应全部来自历史轨迹，因此离线、零成本、
可重复。若历史轨迹不含某工具的记录响应，则该工具回退到真实执行。
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .harness import Harness
from .models import AgentConfig, StepStatus, TestCase, Trace


def _freeze(value: Any) -> str:
    """稳定序列化，消除 dict 键顺序与非 JSON 类型带来的伪差异。"""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def tool_mocks_from_trace(trace: Trace) -> dict[str, list[dict[str, Any]]]:
    """从历史轨迹提取每个工具按调用顺序排列的响应，作为重放 Mock。

    - ``OK`` 步骤 -> ``{"result": ...}``
    - ``ERROR`` 步骤 -> ``{"error": ...}``（含超时与异常）
    - ``INVALID_ARGS`` / ``UNKNOWN_TOOL`` 不产生 Mock：前者在参数校验阶段
      即终止，后者根本不会进入工具执行层。
    """
    mocks: dict[str, list[dict[str, Any]]] = {}
    for step in trace.steps:
        if step.kind != "tool" or not step.tool_name:
            continue
        if step.status == StepStatus.OK:
            spec: dict[str, Any] = {"result": step.result}
        elif step.status == StepStatus.ERROR:
            spec = {"error": step.error or "replayed tool error"}
        else:
            continue
        mocks.setdefault(step.tool_name, []).append(spec)
    return mocks


def replay_planner_factory(trace: Trace):
    """从历史轨迹反推决策序列，作为重放用的脚本化 planner。

    重放验证的对象是"工具环境 + 执行引擎"的复现能力，而非模型本身的随机性，
    因此直接复用轨迹中记录的每次决策（工具名 / 参数 / 最终答案）。
    """
    actions: list[dict[str, Any]] = []
    for step in trace.steps:
        if step.kind == "tool":
            actions.append({"type": "tool", "name": step.tool_name,
                            "arguments": step.arguments or {}})
        elif step.kind == "final":
            actions.append({"type": "final", "answer": trace.answer})

    def planner(state, tool_specs):
        idx = state["steps"]
        if idx < len(actions):
            return dict(actions[idx])
        # 预算耗尽型轨迹没有 final 步骤：重复最后一个工具调用以复现循环。
        if actions and actions[-1]["type"] == "tool":
            return dict(actions[-1])
        return {"type": "final", "answer": trace.answer}

    return planner


def _semantic_step(step) -> dict[str, Any]:
    return {
        "step": step.step,
        "kind": step.kind,
        "tool_name": step.tool_name,
        "arguments": step.arguments,
        "result": step.result,
        "status": step.status.value if hasattr(step.status, "value") else str(step.status),
        "error": step.error,
    }


def _step_key(step) -> tuple:
    """步骤语义指纹：忽略 step 序号、latency、cost 等天然波动字段。"""
    return (
        step.kind,
        step.tool_name,
        _freeze(step.arguments),
        _freeze(step.result),
        step.status.value if hasattr(step.status, "value") else str(step.status),
        step.error or "",
    )


def _summary(trace: Trace) -> dict[str, Any]:
    return {
        "run_id": trace.run_id,
        "status": trace.status,
        "answer": trace.answer,
        "failure": trace.failure.value if hasattr(trace.failure, "value") else str(trace.failure),
        "failure_reason": trace.failure_reason,
        "tool_calls": trace.tool_call_count,
        "cost": trace.cost,
        "total_latency_ms": trace.total_latency_ms,
        "token_total": trace.token_usage.total,
    }


def replay_trace(trace: Trace, harness: Harness, config: AgentConfig) -> tuple[dict[str, Any], Trace]:
    """重放一条历史轨迹。

    返回 ``(对比结果, 重放产生的新 Trace)``。新 Trace 可被持久化，便于在
    轨迹页面直接查看重放结果；对比结果给出逐步骤一致性与总体可复现结论。
    """
    mocks = tool_mocks_from_trace(trace)
    case = TestCase(
        task_id=trace.task_id or "replay",
        name="轨迹重放",
        query=trace.query,
        tool_mocks=mocks,
    )
    replayed = harness.run(
        trace.query, config, case,
        replay_planner_factory(trace),
        run_id=uuid.uuid4().hex,
    )

    original_keys = [_step_key(s) for s in trace.steps]
    replayed_keys = [_step_key(s) for s in replayed.steps]
    steps_detail: list[dict[str, Any]] = []
    for i in range(max(len(trace.steps), len(replayed.steps))):
        orig = trace.steps[i] if i < len(trace.steps) else None
        new = replayed.steps[i] if i < len(replayed.steps) else None
        match = (
            orig is not None and new is not None
            and original_keys[i] == replayed_keys[i]
        )
        steps_detail.append({
            "index": i,
            "match": match,
            "original": _semantic_step(orig) if orig else None,
            "replayed": _semantic_step(new) if new else None,
        })

    # 可复现性只比较"执行路径"（决策序列 + 工具响应），不比较 status 标签：
    # 原始轨迹的 status 会被评测层写回为 FAILED，而重放层只复现执行过程，
    # 两者的标签差异属于评测结论，不是执行路径的不可复现。
    reproducible = (
        len(original_keys) == len(replayed_keys)
        and original_keys == replayed_keys
    )
    recorded = sum(len(v) for v in mocks.values())
    tool_steps = sum(1 for s in trace.steps if s.kind == "tool")
    result = {
        "run_id": trace.run_id,
        "replay_run_id": replayed.run_id,
        "reproducible": reproducible,
        "original": _summary(trace),
        "replayed": _summary(replayed),
        "steps": steps_detail,
        "tool_responses_recorded": recorded,
        "tool_calls_in_trace": tool_steps,
        "notes": (
            "工具响应全部来自历史轨迹；未记录响应的工具会回退到真实执行。"
            if recorded < tool_steps else
            "全部工具响应均由历史轨迹固化，重放在离线可复现环境中完成。"
        ),
    }
    return result, replayed
