"""文件持久化状态存储（单机原型）。

把配置版本 / 模型接入 / 测试集 / 评测报告 / 执行轨迹统一保存为一个 JSON 文档，
服务重启后真实评测数据仍然可用。写入采用"临时文件 + 原子替换"，配合可重入锁
保证并发请求下的数据一致性。

``StateStore`` 只负责 JSON 的加载与落盘，不感知 Pydantic 模型；模型与字典的
转换由调用方（``api.create_app``）完成。
"""
from __future__ import annotations

import json
import os
import threading


def _default_state() -> dict:
    return {
        "configs": {},          # {version: AgentConfig dict}
        "models": {},           # {name: ModelSpec dict}
        "suites": {},           # {suite_id: TestSuite dict}
        "reports": {},          # {suite_id: {version: EvalReport dict}}
        "traces": {},           # {run_id: Trace dict}
    }


class StateStore:
    """JSON 文件后端的状态存储。``path`` 为 None 时退化为纯内存。"""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = str(path) if path else None
        self._lock = threading.RLock()
        self._data = _default_state()
        if self.path and os.path.exists(self.path):
            self._load()

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError):
            # 文件损坏时退回空状态，不阻塞启动。
            raw = None
        state = _default_state()
        if isinstance(raw, dict):
            state.update(raw)
        # 只接受合法子结构，防御性兜底。
        for key in state:
            if not isinstance(state[key], dict):
                state[key] = {}
        self._data = state

    def persist(self) -> None:
        """原子写入磁盘；``path`` 为 None 时为无操作（纯内存模式）。"""
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with self._lock:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)

    # ---- 类型化访问（返回底层 dict，可原地读写） ----
    @property
    def configs(self) -> dict:
        return self._data["configs"]

    @property
    def models(self) -> dict:
        return self._data["models"]

    @property
    def suites(self) -> dict:
        return self._data["suites"]

    @property
    def reports(self) -> dict:
        return self._data["reports"]

    @property
    def traces(self) -> dict:
        return self._data["traces"]

    def is_empty(self) -> bool:
        return not any(self._data.values())
