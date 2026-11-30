"""Prompt 与 Agent 配置版本管理 + 多模型统一接入。

Agent 配置（系统提示词、模型、步数上限、工具集）以版本为单位保存，评测时按
版本复现；模型以注册表管理（base_url / model / api_key），从而在同一个 harness
上切换 DeepSeek、Qwen、OpenAI 等 OpenAI 兼容端点。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .models import AgentConfig


def version_key(version: str):
    """自然排序键：v0.2 < v0.9 < v0.10；无数字的版本号按字符串排。"""
    parts = re.findall(r"\d+|\D+", version or "")
    if not parts:
        return (1, ())
    # 每段统一为 (是否文本, 数值, 文本)，避免 int 与 str 直接比较报错。
    return (0, tuple((1, 0, p) if not p.isdigit() else (0, int(p), "") for p in parts))


@dataclass
class ModelSpec:
    """一个 OpenAI 兼容模型端点的接入配置。"""
    name: str
    model: str
    base_url: str | None = None
    api_key: str = ""
    provider: str = "openai-compatible"

    @classmethod
    def from_env(cls, name: str, env_model: str, env_base_url: str | None = None,
                 env_key: str | None = None, provider: str = "openai-compatible") -> "ModelSpec":
        return cls(name=name, model=os.environ.get(env_model, "deepseek-chat"),
                   base_url=os.environ.get(env_base_url) if env_base_url else None,
                   api_key=os.environ.get(env_key, ""), provider=provider)


class ConfigRegistry:
    """内存版配置/模型注册表（单机原型；可替换为 PostgreSQL 持久化）。"""

    def __init__(self):
        self._configs: dict[str, AgentConfig] = {}
        self._models: dict[str, ModelSpec] = {}
        self._active_version: str | None = None

    # ---- Agent 配置版本 ----
    def save_config(self, config: AgentConfig) -> AgentConfig:
        self._configs[config.version] = config
        if self._active_version is None:
            self._active_version = config.version
        return config

    def get_config(self, version: str) -> AgentConfig:
        if version not in self._configs:
            raise KeyError(version)
        return self._configs[version]

    def delete_config(self, version: str) -> bool:
        if version not in self._configs:
            return False
        del self._configs[version]
        if self._active_version == version:
            self._active_version = max(self._configs, key=version_key) if self._configs else None
        return True

    def list_configs(self) -> list[AgentConfig]:
        return sorted(self._configs.values(), key=lambda c: version_key(c.version))

    def restore(self, configs: dict[str, AgentConfig],
                models: dict[str, "ModelSpec"]) -> None:
        """从持久化存储恢复配置与模型（服务重启后调用）。"""
        self._configs = dict(configs)
        self._models = dict(models)
        self._active_version = max(self._configs, key=version_key) if self._configs else None

    def set_active(self, version: str) -> AgentConfig:
        cfg = self.get_config(version)
        self._active_version = version
        return cfg

    def active(self) -> AgentConfig | None:
        return self._configs.get(self._active_version) if self._active_version else None

    # ---- 模型注册 ----
    def register_model(self, spec: ModelSpec) -> ModelSpec:
        self._models[spec.name] = spec
        return spec

    def delete_model(self, name: str) -> bool:
        if name not in self._models:
            return False
        del self._models[name]
        return True

    def get_model(self, name: str) -> ModelSpec:
        if name not in self._models:
            raise KeyError(name)
        return self._models[name]

    def list_models(self) -> list[ModelSpec]:
        return list(self._models.values())
