"""可选 API Key 鉴权。

默认关闭（单机离线评测无需密钥，保持开箱即用）；通过 ``create_app(api_key=...)``
或环境变量 ``AGENTLAB_API_KEY`` 启用后，所有 ``/api/v1/*`` 写/读接口要求在
``X-API-Key`` 头（或 ``api_key`` 查询参数，便于浏览器直接访问）提供正确密钥，
否则返回 401。静态首页与静态资源始终放行，便于本地仪表盘展示。

密钥比较用 ``hmac.compare_digest`` 防时序侧信道；支持配置多个密钥（逗号分隔）。
"""
from __future__ import annotations

import hmac
import os
from typing import Iterable

from fastapi import HTTPException


def keys_from_env() -> list[str]:
    """从 ``AGENTLAB_API_KEY`` 读取密钥列表（逗号分隔，忽略空项）。"""
    raw = os.environ.get("AGENTLAB_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def require_api_key(keys: Iterable[str]):
    """生成 FastAPI 依赖：请求必须携带一个合法密钥。

    ``keys`` 为空时返回一个 no-op 依赖（鉴权关闭）。
    """
    accepted = tuple(keys)

    def _dependency(x_api_key: str | None = None, api_key: str | None = None) -> None:
        if not accepted:
            return
        supplied = x_api_key or api_key or ""
        if not any(hmac.compare_digest(supplied, k) for k in accepted):
            raise HTTPException(401, "invalid or missing API key")

    return _dependency
