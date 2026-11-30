"""基于 psycopg 3 的 PostgreSQL 任务与轨迹存储。

与 :class:`agent_core.runtime.Store` 接口兼容（save / load / span / traces / path），
可直接传给 ``Runtime`` 或 ``LangGraphRuntime``。使用 psycopg 参数占位符 ``%s``
和 PostgreSQL DDL，而不是 SQLite 的 ``executescript`` / ``?``。
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import time
import uuid
from typing import Any

DDL = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    state JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS spans (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    name TEXT,
    status TEXT,
    duration DOUBLE PRECISION,
    created DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS spans_run_id_idx ON spans(run_id);
"""


class PostgresStore:
    """PostgreSQL 版存储（``path`` 为 libpq 连接串 / DSN）。"""

    placeholder = "%s"

    def __init__(self, dsn: str):
        self.path = dsn
        with self.connect() as connection:
            connection.execute(DDL)

    @contextmanager
    def connect(self):
        # 延迟导入：未安装 psycopg 时不影响其余模块加载。
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(self.path, row_factory=dict_row) as connection:
            yield connection

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO runs (id, state) VALUES (%s, %s) "
                "ON CONFLICT (id) DO UPDATE SET state = EXCLUDED.state",
                (run_id, json.dumps(state, ensure_ascii=False)),
            )

    def load(self, run_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state FROM runs WHERE id = %s", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(run_id)
        state = row["state"]
        return state if isinstance(state, dict) else json.loads(state)

    def span(self, run_id: str, name: str, status: str, duration: float) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO spans (id, run_id, name, status, duration, created) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (uuid.uuid4().hex, run_id, name, status, duration, time.time()),
            )

    def traces(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM spans WHERE run_id = %s ORDER BY created", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]
