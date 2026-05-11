"""配置加载：合并 YAML 配置 + .env 环境变量。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class LLMConfig:
    """LLM 客户端配置。"""

    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str | None = None
    temperature: float = 0.6
    top_p: float = 0.95
    max_output_tokens: int = 8000
    max_context_tokens: int = 128_000
    request_timeout_s: int = 600
    retry_attempts: int = 5
    retry_initial_wait_s: int = 2
    stream: bool = True


@dataclass
class TranslationConfig:
    """翻译策略配置。"""

    source_language: str = "日文"
    target_language: str = "简体中文"
    style_card: str = "default"
    chunk_target_tokens: int = 4000
    chunk_max_tokens: int = 6000
    chunk_min_tail_tokens: int = 600
    recent_window_pairs: int = 2
    compression_threshold: float = 0.6
    extract_glossary: bool = True
    refresh_summary_every_n_chunks: int = 8


@dataclass
class OutputConfig:
    """输出配置。"""

    base_dir: str = "output"
    save_bilingual: bool = True
    save_jsonl_trace: bool = True


@dataclass
class SessionConfig:
    """会话/断点续译配置。"""

    base_dir: str = "sessions"
    save_every_chunk: bool = True


@dataclass
class AppConfig:
    """根配置。"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    project_root: Path = field(default_factory=Path.cwd)


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """递归合并 dict（src 覆盖 dst）。"""
    out = dict(dst)
    for k, v in src.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _dataclass_from_dict(cls, data: dict[str, Any]):
    """把嵌套 dict 注入到 dataclass 的字段中（忽略 dataclass 不认识的键）。"""
    if not data:
        return cls()
    field_names = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in data.items() if k in field_names}
    return cls(**filtered)


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> AppConfig:
    """加载配置。

    顺序：
    1. 读 `<project_root>/config/default.yaml` 作为基线
    2. 如果传入 `config_path` 则用其覆盖
    3. 加载 `.env`；环境变量优先级最高（覆盖 YAML 中的 llm 段）

    @param {string|Path|null} config_path - 用户自定义配置文件路径。
    @param {string|Path|null} project_root - 项目根目录；默认 cwd。
    @returns {AppConfig} 合并后的配置。
    """
    root = Path(project_root or Path.cwd()).resolve()

    default_yaml = root / "config" / "default.yaml"
    base: dict[str, Any] = {}
    if default_yaml.exists():
        base = yaml.safe_load(default_yaml.read_text(encoding="utf-8")) or {}

    if config_path:
        cp = Path(config_path)
        if not cp.is_absolute():
            cp = root / cp
        user_cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
        base = _merge(base, user_cfg)

    load_dotenv(root / ".env", override=False)

    env_overrides: dict[str, Any] = {}
    if v := os.getenv("DEEPSEEK_API_KEY"):
        env_overrides["api_key"] = v
    if v := os.getenv("DEEPSEEK_BASE_URL"):
        env_overrides["base_url"] = v
    if v := os.getenv("DEEPSEEK_MODEL"):
        env_overrides["model"] = v
    if env_overrides:
        base.setdefault("llm", {}).update(env_overrides)

    return AppConfig(
        llm=_dataclass_from_dict(LLMConfig, base.get("llm", {})),
        translation=_dataclass_from_dict(TranslationConfig, base.get("translation", {})),
        output=_dataclass_from_dict(OutputConfig, base.get("output", {})),
        session=_dataclass_from_dict(SessionConfig, base.get("session", {})),
        project_root=root,
    )
