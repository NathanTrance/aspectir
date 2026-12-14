"""Layered configuration: defaults < YAML < environment (< CLI flags).

Secrets (API keys) are ONLY ever read from the process environment
(LLM_API_KEY), never from YAML files, caches, logs or command lines.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from aspectir import __version__
from aspectir.errors import ConfigError

log = logging.getLogger(__name__)

# LLM concurrency contract: provider may ban abusive parallelism.
# Absolute ceiling of 2 enforced everywhere; default 1.
LLM_CONCURRENCY_DEFAULT = 1
LLM_CONCURRENCY_MAX = 2
LLM_CONCURRENCY_ENV = "LLM_CONCURRENCY"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str = "disabled"  # disabled | mock | replay | live
    provider: str = "openai_compatible"
    base_url: str = ""
    model: str = "deepseek-ai/DeepSeek-V4.1-Flash"
    api_key: str = ""  # populated from env only
    max_requests: int = 0
    max_input_tokens: int = 0
    max_output_tokens: int = 0
    timeout_seconds: float = 120.0
    max_retries: int = 3
    concurrency: int = LLM_CONCURRENCY_DEFAULT
    batch_size: int = 8
    leases_seconds: float = 600.0


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    candidate_k: int = 100


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_metric: str = "ndcg@10"
    ks: list[int] = Field(default_factory=lambda: [10, 100])
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 42


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_path: str = ""  # local directory; never a hub id at run time
    groups_file: str = "groups.jsonl"  # T2 structured default; T1 uses groups_t1.jsonl
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr: float = 2e-5
    epochs: int = 2
    max_length: int = 256
    microbatch_groups: int = 4
    grad_accumulation: int = 8
    temperature: float = 0.05
    explicit_negatives_per_group: int = 4
    seeds: list[int] = Field(default_factory=lambda: [42])
    torch_dtype: str = "bfloat16"


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "fixture"
    adapter: str = "mams"  # mams | acos
    domain: str = "restaurant"
    path: str = ""


class AspectIRConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offline: bool = False
    data_dir: str = "data"
    prepared_dir: str = "data/prepared"
    benchmark_dir: str = "data/benchmark"
    runs_dir: str = "runs"
    cache_dir: str = "data/cache"
    offline_flags: dict[str, bool] = Field(default_factory=dict)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    corpora: list[CorpusConfig] = Field(default_factory=list)
    config_path: str | None = None
    aspectir_version: str = __version__

    def redacted(self) -> dict[str, Any]:
        d = self.model_dump()
        key = d.get("llm", {}).get("api_key")
        d["llm"]["api_key"] = "***set***" if key else ""
        if d["llm"].get("base_url"):
            d["llm"]["base_url"] = _host_only(d["llm"]["base_url"])
        return d


def _host_only(url: str) -> str:
    m = re.match(r"^(https?://)([^/?#]+)", url)
    if not m:
        return "<invalid>"
    return m.group(1) + m.group(2)


def load_env_file(path: str | Path) -> dict[str, str]:
    """Minimal .env parser (KEY=VALUE, comments with #). Never overrides
    existing process env."""
    values: dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        return values
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


_ENV_OVERRIDES = {
    "LLM_MODE": ("llm", "mode", str),
    "LLM_PROVIDER": ("llm", "provider", str),
    "LLM_BASE_URL": ("llm", "base_url", str),
    "LLM_MODEL": ("llm", "model", str),
    "LLM_MAX_REQUESTS": ("llm", "max_requests", int),
    "LLM_MAX_INPUT_TOKENS": ("llm", "max_input_tokens", int),
    "LLM_MAX_OUTPUT_TOKENS": ("llm", "max_output_tokens", int),
    "LLM_TIMEOUT_SECONDS": ("llm", "timeout_seconds", float),
    "LLM_MAX_RETRIES": ("llm", "max_retries", int),
    LLM_CONCURRENCY_ENV: ("llm", "concurrency", int),
    "LLM_BATCH_SIZE": ("llm", "batch_size", int),
    "ASPECTIR_DATA_DIR": (None, "data_dir", str),
    "ASPECTIR_RUNS_DIR": (None, "runs_dir", str),
    "ASPECTIR_CACHE_DIR": (None, "cache_dir", str),
}


def _apply_env(cfg: AspectIRConfig, env: dict[str, str]) -> AspectIRConfig:
    updates: dict[str, Any] = {}
    for env_key, (section, field, cast) in _ENV_OVERRIDES.items():
        if env_key not in env or env[env_key].strip() == "":
            continue
        raw = env[env_key].strip()
        try:
            value = cast(raw)
        except ValueError as e:
            raise ConfigError(f"invalid {env_key}={raw!r}: {e}") from e
        if section:
            updates.setdefault(section, {})[field] = value
        else:
            updates[field] = value
    if updates:
        merged = _merge_dict(cfg.model_dump(), updates)
        cfg = AspectIRConfig.model_validate(merged)  # revalidate: model_copy(update=dict) would leave plain dicts
    return cfg


def _apply_secrets(cfg: AspectIRConfig, env: dict[str, str]) -> AspectIRConfig:
    # Never from YAML. Strip it even if someone put it there.
    llm = cfg.llm.model_copy(update={"api_key": env.get("LLM_API_KEY", "").strip()})
    return cfg.model_copy(update={"llm": llm})


def _merge_dict(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path | None = None,
    *,
    offline_flag: bool = False,
    env_file: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> AspectIRConfig:
    env = dict(env if env is not None else os.environ)
    if env_file is not None:
        for k, v in load_env_file(env_file).items():
            env.setdefault(k, v)

    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"invalid YAML in {p}: {e}") from e

    cfg = AspectIRConfig.model_validate(data)
    cfg = _apply_env(cfg, env)
    cfg = _apply_secrets(cfg, env)

    # Concurrency contract: default 1, hard ceiling 2 (provider ban risk).
    if cfg.llm.concurrency < 1:
        cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"concurrency": 1})})
    if cfg.llm.concurrency > LLM_CONCURRENCY_MAX:
        log.warning(
            "LLM_CONCURRENCY=%d exceeds hard cap %d — clamped (provider may ban "
            "aggressive parallelism). Default stays 1.",
            cfg.llm.concurrency, LLM_CONCURRENCY_MAX,
        )
        cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"concurrency": LLM_CONCURRENCY_MAX})})

    if cfg.llm.mode not in {"disabled", "mock", "replay", "live"}:
        raise ConfigError(f"invalid LLM_MODE={cfg.llm.mode!r}")

    offline_env = env.get("ASPECTIR_OFFLINE", "").strip()
    if offline_env:
        from aspectir.offline import env_flag, resolve_offline

        cfg = cfg.model_copy(
            update={
                "offline": resolve_offline(cli_flag=offline_flag, config_value=cfg.offline, env=env),
                "offline_flags": {v: env_flag(v, env) for v in ("ASPECTIR_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
            }
        )
    elif offline_flag:
        cfg = cfg.model_copy(update={"offline": True})

    cfg = cfg.model_copy(update={"config_path": str(path) if path else None})
    return cfg


def require_live_prerequisites(cfg: AspectIRConfig) -> None:
    """Validate live LLM mode before any request may go out."""
    llm = cfg.llm
    if llm.mode != "live":
        return
    if cfg.offline:
        raise ConfigError("offline mode is active: LLM_MODE=live is forbidden")
    if not llm.base_url:
        raise ConfigError("LLM_MODE=live requires LLM_BASE_URL (blank means unconfigured)")
    if not llm.api_key:
        raise ConfigError("LLM_MODE=live requires LLM_API_KEY in the environment")
    if llm.max_requests <= 0:
        raise ConfigError("LLM_MODE=live requires an explicit LLM_MAX_REQUESTS budget > 0")


def config_fingerprint(cfg: AspectIRConfig) -> str:
    import hashlib
    import json

    payload = json.dumps(cfg.redacted(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
