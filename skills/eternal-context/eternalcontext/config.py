"""YAML configuration loader with environment variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class LocalModelConfig:
    provider: str = "ollama"
    model: str = "hermes3:8b"
    host: str = "http://127.0.0.1:11434"
    timeout_seconds: int = 120
    temperature: float = 0.7
    max_tokens: int = 4096


@dataclass
class CloudProviderConfig:
    model: str = ""
    max_tokens: int = 8192
    timeout_seconds: int = 180


@dataclass
class RoutingConfig:
    complexity_threshold: float = 0.6
    max_local_retries: int = 1
    fallback_chain: list[str] = field(default_factory=lambda: ["anthropic", "gemini"])


@dataclass
class ModelsConfig:
    local: LocalModelConfig = field(default_factory=LocalModelConfig)
    cloud: dict[str, CloudProviderConfig] = field(default_factory=dict)
    routing: RoutingConfig = field(default_factory=RoutingConfig)


@dataclass
class TierConfig:
    max_tokens: int = 4000
    eviction: str = "importance_weighted"
    compression_ratio: float = 7.6
    max_anchors: int = 100000


@dataclass
class ConsolidationConfig:
    threshold_tokens: int = 2000
    entropy_weight: float = 0.3
    drift_weight: float = 0.3
    retrieval_weight: float = 0.4


@dataclass
class EmbeddingsConfig:
    model: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 32
    cache_size: int = 10000


@dataclass
class QualityConfig:
    min_precision: float = 0.85
    min_fidelity: float = 0.95
    max_latency_ms: float = 10.0


@dataclass
class MemoryConfig:
    database_path: str = "./data/memory.db"
    tier1: TierConfig = field(default_factory=lambda: TierConfig(max_tokens=4000))
    tier2: TierConfig = field(default_factory=lambda: TierConfig(max_tokens=32000))
    tier3: TierConfig = field(default_factory=lambda: TierConfig(max_anchors=100000))
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)


@dataclass
class SDIWeights:
    importance: float = 0.4
    recency: float = 0.2
    uniqueness: float = 0.2
    relevance: float = 0.2


@dataclass
class SDIConfig:
    weights: SDIWeights = field(default_factory=SDIWeights)
    context_budget_tokens: int = 3000


@dataclass
class ToolsConfig:
    timeout_seconds: int = 30


@dataclass
class CLIConfig:
    prompt: str = "eternal> "
    max_history: int = 1000


@dataclass
class Config:
    models: ModelsConfig = field(default_factory=ModelsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    sdi: SDIConfig = field(default_factory=SDIConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    cli: CLIConfig = field(default_factory=CLIConfig)
    base_dir: Path = field(default_factory=lambda: Path("."))


def _merge_dict(base: dict, override: dict) -> dict:
    """Deep merge override into base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _merge_dict(result[k], v)
        else:
            result[k] = v
    return result


def _build_dataclass(cls, data: dict):
    """Recursively build a dataclass from a dict, ignoring unknown keys."""
    if not isinstance(data, dict):
        return data
    hints = {f.name: f.type for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    kwargs = {}
    for name, fld in cls.__dataclass_fields__.items():  # type: ignore[attr-defined]
        if name not in data:
            continue
        val = data[name]
        # Handle nested dataclasses
        ftype = fld.type
        if isinstance(ftype, str):
            ftype = eval(ftype, {**globals(), **{c.__name__: c for c in [
                LocalModelConfig, CloudProviderConfig, RoutingConfig, ModelsConfig,
                TierConfig, ConsolidationConfig, EmbeddingsConfig, QualityConfig,
                MemoryConfig, SDIWeights, SDIConfig, ToolsConfig, CLIConfig,
            ]}})
        if isinstance(ftype, type) and hasattr(ftype, "__dataclass_fields__") and isinstance(val, dict):
            kwargs[name] = _build_dataclass(ftype, val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def load_config(path: Optional[str] = None) -> Config:
    """Load configuration from YAML file with env var overrides."""
    if path is None:
        # Look for config relative to the package
        pkg_dir = Path(__file__).parent.parent
        path = str(pkg_dir / "config" / "default.yaml")

    config_path = Path(path)
    if not config_path.exists():
        return Config()

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    # Environment variable overrides
    env_overrides = {
        "OLLAMA_HOST": ("models", "local", "host"),
        "OLLAMA_MODEL": ("models", "local", "model"),
        "ETERNAL_DB_PATH": ("memory", "database_path"),
        "ETERNAL_EMBEDDING_MODEL": ("memory", "embeddings", "model"),
    }
    for env_key, key_path in env_overrides.items():
        val = os.environ.get(env_key)
        if val is not None:
            d = raw
            for k in key_path[:-1]:
                d = d.setdefault(k, {})
            d[key_path[-1]] = val

    # Build config
    config = Config()

    if "models" in raw:
        m = raw["models"]
        if "local" in m:
            config.models.local = _build_dataclass(LocalModelConfig, m["local"])
        if "cloud" in m:
            for provider, pconf in m["cloud"].items():
                config.models.cloud[provider] = _build_dataclass(CloudProviderConfig, pconf)
        if "routing" in m:
            config.models.routing = _build_dataclass(RoutingConfig, m["routing"])

    if "memory" in raw:
        mem = raw["memory"]
        if "database_path" in mem:
            config.memory.database_path = mem["database_path"]
        if "tier1" in mem:
            config.memory.tier1 = _build_dataclass(TierConfig, mem["tier1"])
        if "tier2" in mem:
            config.memory.tier2 = _build_dataclass(TierConfig, mem["tier2"])
        if "tier3" in mem:
            config.memory.tier3 = _build_dataclass(TierConfig, mem["tier3"])
        if "consolidation" in mem:
            config.memory.consolidation = _build_dataclass(ConsolidationConfig, mem["consolidation"])
        if "embeddings" in mem:
            config.memory.embeddings = _build_dataclass(EmbeddingsConfig, mem["embeddings"])
        if "quality" in mem:
            config.memory.quality = _build_dataclass(QualityConfig, mem["quality"])

    if "sdi" in raw:
        s = raw["sdi"]
        if "weights" in s:
            config.sdi.weights = _build_dataclass(SDIWeights, s["weights"])
        if "context_budget_tokens" in s:
            config.sdi.context_budget_tokens = s["context_budget_tokens"]

    if "tools" in raw:
        config.tools = _build_dataclass(ToolsConfig, raw["tools"])
    if "cli" in raw:
        config.cli = _build_dataclass(CLIConfig, raw["cli"])

    config.base_dir = config_path.parent.parent
    return config
