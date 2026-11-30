"""评价机制：确定性断言 + LLM-as-a-Judge。

- 确定性断言：对轨迹与最终答案做精确、可复现的检查（零成本、零漂移），是回归
  评测与门禁的基石。
- LLM-as-a-Judge：在确定性断言通过后，对最终答案做语义质量复核（可选、需 LLM），
  用于捕捉"答案形式正确但语义不到位"的情况。
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
from typing import Any

from .models import Assertion, TestCase, Trace


def _check(trace: Trace, a: Assertion) -> bool:
    answer = trace.answer or ""
    if a.type == "answer_contains":
        return a.value in answer
    if a.type == "answer_not_contains":
        return a.value not in answer
    if a.type == "answer_equals":
        return answer.strip() == a.value.strip()
    if a.type == "tool_called":
        return any(s.kind == "tool" and s.tool_name == a.tool_name for s in trace.steps)
    if a.type == "tool_not_called":
        return not any(s.kind == "tool" and s.tool_name == a.tool_name for s in trace.steps)
    if a.type == "tool_result_contains":
        for s in trace.steps:
            if s.kind == "tool" and s.tool_name == a.tool_name:
                if a.value in json.dumps(s.result, ensure_ascii=False):
                    return True
        return False
    return False


def evaluate_assertions(trace: Trace, test_case: TestCase) -> dict[str, bool]:
    """逐条评估确定性断言，返回 {断言键: 是否通过}。"""
    results: dict[str, bool] = {}
    for i, a in enumerate(test_case.assertions):
        label = a.type + (f":{a.tool_name}" if a.tool_name else "")
        results[f"{i}:{label}:{a.value}"] = _check(trace, a)
    return results


def all_passed(results: dict[str, bool]) -> bool:
    return all(results.values()) if results else True


class LLMJudge:
    """LLM-as-a-Judge：对最终答案做语义质量复核。

    ``client`` 为实现 ``chat`` 的 agent_core.gateway.LLMClient。返回
    ``{"score": float, "passed": bool, "rationale": str}``；无 client 时退化为
    确定性兜底（答案是否包含参考关键词）。
    """

    def __init__(self, client=None):
        self.client = client

    async def judge(self, query: str, answer: str, reference: str = "") -> dict[str, Any]:
        if self.client is None:
            passed = bool(answer) and (reference == "" or reference in answer)
            return {"score": 1.0 if passed else 0.0, "passed": passed,
                    "rationale": "deterministic fallback (no LLM judge configured)"}
        messages = [
            {"role": "system", "content":
             "你是 Agent 评测裁判。判断回答是否满足任务，仅输出 JSON："
             '{"score": 0~1 的小数, "passed": true/false, "rationale": "一句中文理由"}'},
            {"role": "user", "content": f"任务：{query}\n参考答案要点：{reference}\nAgent 回答：{answer}"},
        ]
        result = await self.client.chat(messages, [])
        text = (result.final_text or "").strip()
        try:
            start, end = text.find("{"), text.rfind("}") + 1
            return json.loads(text[start:end])
        except Exception:
            return {"score": 0.5, "passed": bool(answer), "rationale": text}

    def judge_sync(self, query: str, answer: str, reference: str = "") -> dict[str, Any]:
        """同步包装：供同步评测循环调用（异步服务可直接使用 :meth:`judge`）。"""
        if self.client is None:
            passed = bool(answer) and (reference == "" or reference in answer)
            return {"score": 1.0 if passed else 0.0, "passed": passed,
                    "rationale": "deterministic fallback (no LLM judge configured)"}
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.judge(query, answer, reference))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                lambda: asyncio.run(self.judge(query, answer, reference))
            ).result()


def reference_from_case(test_case: TestCase) -> str:
    """从用例的参考答案类断言中提取裁判参考要点。"""
    for assertion in test_case.assertions:
        if assertion.type in ("answer_contains", "answer_equals") and assertion.value:
            return assertion.value
    return ""
