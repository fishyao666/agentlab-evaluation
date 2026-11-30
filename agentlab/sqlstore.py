"""关系型持久化后端（可插拔 DSN）。

把配置版本 / 模型 / 测试集 / 评测报告 / 执行轨迹存进规范化的 SQLite 表，
替代单 JSON 文档；对外暴露与 :class:`agentlab.store.StateStore` 完全一致的
接口（``configs`` / ``models`` / ``suites`` / ``reports`` / ``traces`` /
``_data`` / ``persist()`` / ``is_empty()``），因此 ``api.create_app`` 无需
感知底层实现。

DSN 形式：
- ``sqlite:///path/to/state.db``（相对路径）
- ``sqlite:////abs/path/to/state.db``（绝对路径）
- ``sqlite:///:memory:``（纯内存）
- ``postgresql://...``：需要额外安装 ``psycopg[binary]``；未安装时抛出明确
  的安装提示，而不是静默退化为 JSON。

写入使用单事务 + UPSERT，读取在启动时一次性载入内存镜像，兼顾评测读多写少的
特征与崩溃时的原子性。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from typing import Any
from urllib.parse import urlparse

from .store import _default_state

_TABLES = {
    "configs": "CREATE TABLE IF NOT EXISTS configs (key TEXT PRIMARY KEY, payload TEXT NOT NULL)",
    "models": "CREATE TABLE IF NOT EXISTS models (key TEXT PRIMARY KEY, payload TEXT NOT NULL)",
    "suites": "CREATE TABLE IF NOT EXISTS suites (key TEXT PRIMARY KEY, payload TEXT NOT NULL)",
    "reports": ("CREATE TABLE IF NOT EXISTS reports "
                "(suite_id TEXT NOT NULL, version TEXT NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY (suite_id, version))"),
    "traces": "CREATE TABLE IF NOT EXISTS traces (key TEXT PRIMARY KEY, payload TEXT NOT NULL)",
}


def _dsn_target(dsn: str) -> tuple[str, str]:
    """解析 DSN，返回 (backend, target)。非法 DSN 抛出 ValueError。"""
    if not dsn or not isinstance(dsn, str):
        raise ValueError("empty DSN")
    if dsn.startswith("sqlite:///"):
        rest = dsn[len("sqlite:///"):]
        # sqlite:////abs/path 的 rest 以 / 开头，正好是绝对路径
        return "sqlite", rest if rest else ":memory:"
    if dsn.startswith("postgresql://") or dsn.startswith("postgres://"):
        return "postgresql", dsn
    raise ValueError(f"unsupported DSN scheme: {dsn!r} (use sqlite:///... or postgresql://...)")


class SQLStateStore:
    """基于规范化 SQL 表的状态存储；``dsn`` 决定后端。"""

    def __init__(self, dsn: str):
        backend, target = _dsn_target(dsn)
        self.dsn = dsn
        self.backend = backend
        self._lock = threading.RLock()
        self._data: dict[str, Any] = _default_state()
        if backend == "postgresql":
            self._conn = self._open_postgres(target)
            self._param = "%s"
            self._upsert = ("INSERT INTO {t} ({cols}) VALUES ({ph}) "
                            "ON CONFLICT ({conflict}) DO UPDATE SET payload=EXCLUDED.payload")
        else:
            self._conn = sqlite3.connect(target, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._param = "?"
            self._upsert = ("INSERT INTO {t} ({cols}) VALUES ({ph}) "
                            "ON CONFLICT ({conflict}) DO UPDATE SET payload=excluded.payload")
            with self._conn:
                for ddl in _TABLES.values():
                    self._conn.execute(ddl)
        self._load()

    @staticmethod
    def _open_postgres(dsn: str):
        try:
            import psycopg  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL 后端需要 psycopg：pip install 'psycopg[binary]'，"
                "或改用 sqlite:///path/to/state.db"
            ) from exc
        conn = psycopg.connect(dsn)
        with conn.cursor() as cur:
            for ddl in _TABLES.values():
                cur.execute(ddl)
        conn.commit()
        return conn

    def _load(self) -> None:
        state = _default_state()
        with self._conn:
            cur = self._conn.cursor()
            for kind in ("configs", "models", "suites", "traces"):
                rows = cur.execute(f"SELECT key, payload FROM {kind}").fetchall()
                for row in rows:
                    key = row[0] if self.backend == "sqlite" else row[0][0]
                    payload = row[1] if self.backend == "sqlite" else row[0][1]
                    try:
                        state[kind][key] = json.loads(payload)
                    except (TypeError, json.JSONDecodeError):
                        continue
            rows = cur.execute("SELECT suite_id, version, payload FROM reports").fetchall()
            for row in rows:
                if self.backend == "sqlite":
                    sid, ver, payload = row[0], row[1], row[2]
                else:
                    sid, ver, payload = row[0][0], row[0][1], row[0][2]
                try:
                    state["reports"].setdefault(sid, {})[ver] = json.loads(payload)
                except (TypeError, json.JSONDecodeError):
                    continue
        self._data = state

    def persist(self) -> None:
        """单事务原子写入全部集合；内存模式（``:memory:``）退化为无操作。"""
        if self.backend == "sqlite" and self.dsn.endswith(":memory:"):
            return
        with self._lock:
            with self._conn:
                cur = self._conn.cursor()
                for kind in ("configs", "models", "suites", "traces"):
                    cur.execute(f"DELETE FROM {kind}")
                    rows = [(k, json.dumps(v, ensure_ascii=False))
                            for k, v in self._data[kind].items()]
                    if rows:
                        cur.executemany(
                            self._upsert.format(t=kind, cols="key, payload",
                                                ph=f"{self._param}, {self._param}",
                                                conflict="key"),
                            rows,
                        )
                cur.execute("DELETE FROM reports")
                rows = [(sid, ver, json.dumps(rep, ensure_ascii=False))
                        for sid, versions in self._data["reports"].items()
                        for ver, rep in versions.items()]
                if rows:
                    cur.executemany(
                        self._upsert.format(t="reports", cols="suite_id, version, payload",
                                            ph=", ".join([self._param] * 3),
                                            conflict="suite_id, version"),
                        rows,
                    )

    # ---- 与 StateStore 一致的类型化访问 ----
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

    @property
    def path(self) -> str | None:
        """兼容旧代码里对 ``store.path`` 的读取。"""
        if self.backend == "sqlite" and not self.dsn.endswith(":memory:"):
            return _dsn_target(self.dsn)[1]
        return None

    def is_empty(self) -> bool:
        return not any(self._data.values())

    def close(self) -> None:
        with self._lock:
            self._conn.close()
