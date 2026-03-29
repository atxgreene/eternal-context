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


# --- Mnemosyne Feature Configs ---

@dataclass
class SessionContinuityConfig:
    enabled: bool = True
    sessions_to_load: int = 5
    max_summary_tokens: int = 500


@dataclass
class StreamingConfig:
    enabled: bool = True


@dataclass
class RecencyDecayConfig:
    enabled: bool = True
    lambda_: float = 0.001
    decay_interval_turns: int = 10


@dataclass
class ReflectionConfig:
    enabled: bool = True
    interval_turns: int = 5
    importance: float = 0.85


@dataclass
class FeedbackConfig:
    enabled: bool = True
    boost_delta: float = 0.15
    penalty_delta: float = 0.1


@dataclass
class ExtractionConfig:
    enabled: bool = True
    use_llm: bool = False


@dataclass
class DualRetrievalConfig:
    enabled: bool = True
    bm25_weight: float = 0.4
    dense_weight: float = 0.6


@dataclass
class DeduplicationConfig:
    enabled: bool = True
    threshold: float = 0.9
    run_on_startup: bool = True


@dataclass
class ToolDiscoveryConfig:
    enabled: bool = True
    skills_dir: str = "../../skills"


@dataclass
class TaskScopeConfig:
    enabled: bool = True


@dataclass
class HeartbeatConfig:
    enabled: bool = True
    auto_resume: bool = False


@dataclass
class ValidationConfig:
    enabled: bool = False
    min_judgment_score: float = 0.6
    retry_on_failure: bool = True


@dataclass
class ForgettingConfig:
    enabled: bool = True
    base_half_life_hours: float = 24.0
    access_boost_factor: float = 1.5
    eviction_threshold: float = 0.1
    apply_interval_turns: int = 20


@dataclass
class PredictiveConfig:
    enabled: bool = True
    momentum_window: int = 3
    momentum_weight: float = 0.3


@dataclass
class DistillationConfig:
    enabled: bool = True
    fallback_to_heuristic: bool = True


@dataclass
class MultiModalConfig:
    enabled: bool = False
    clip_model: str = "openai/clip-vit-base-patch32"


@dataclass
class SharingConfig:
    enabled: bool = False
    shared_db_path: str = "./data/shared_memory.db"
    instance_id: str = "auto"


@dataclass
class AdversarialConfig:
    enabled: bool = True
    auto_audit_on_startup: bool = False


@dataclass
class SafetyMnemosyneConfig:
    level: str = "standard"  # "permissive", "standard", "strict"
    log_all_tool_calls: bool = True
    detect_injections: bool = True
    detect_sensitive_data: bool = True
    require_approval_for_writes: bool = True
    max_tool_calls_per_turn: int = 10
    rate_limit_per_minute: int = 30


@dataclass
class IdentityConfig:
    enabled: bool = True
    learn_from_conversations: bool = True


@dataclass
class ObsidianConfig:
    enabled: bool = True
    vault_path: str = ""
    sync_interval: int = 300
    auto_export_sessions: bool = True
    auto_export_knowledge_graph: bool = True
    auto_export_goals: bool = True
    auto_export_daily_notes: bool = True
    watch_inbox: bool = True
    import_tagged: bool = True
    tag: str = "#mnemosyne"
    subfolder: str = "Mnemosyne"


@dataclass
class MnemosyneConfig:
    session_continuity: SessionContinuityConfig = field(default_factory=SessionContinuityConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    recency_decay: RecencyDecayConfig = field(default_factory=RecencyDecayConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    dual_retrieval: DualRetrievalConfig = field(default_factory=DualRetrievalConfig)
    deduplication: DeduplicationConfig = field(default_factory=DeduplicationConfig)
    tool_discovery: ToolDiscoveryConfig = field(default_factory=ToolDiscoveryConfig)
    task_scope: TaskScopeConfig = field(default_factory=TaskScopeConfig)
    heartbeat: HeartbeatConfig = field(default_factory=HeartbeatConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    forgetting: ForgettingConfig = field(default_factory=ForgettingConfig)
    predictive: PredictiveConfig = field(default_factory=PredictiveConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    multimodal: MultiModalConfig = field(default_factory=MultiModalConfig)
    sharing: SharingConfig = field(default_factory=SharingConfig)
    adversarial: AdversarialConfig = field(default_factory=AdversarialConfig)
    safety: SafetyMnemosyneConfig = field(default_factory=SafetyMnemosyneConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)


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
    mnemosyne: MnemosyneConfig = field(default_factory=MnemosyneConfig)
    obsidian: ObsidianConfig = field(default_factory=ObsidianConfig)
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

    # Parse mnemosyne feature configs
    if "mnemosyne" in raw:
        mn = raw["mnemosyne"]
        mc = config.mnemosyne
        feature_map = {
            "session_continuity": (SessionContinuityConfig, "session_continuity"),
            "streaming": (StreamingConfig, "streaming"),
            "recency_decay": (RecencyDecayConfig, "recency_decay"),
            "reflection": (ReflectionConfig, "reflection"),
            "feedback": (FeedbackConfig, "feedback"),
            "extraction": (ExtractionConfig, "extraction"),
            "dual_retrieval": (DualRetrievalConfig, "dual_retrieval"),
            "deduplication": (DeduplicationConfig, "deduplication"),
            "tool_discovery": (ToolDiscoveryConfig, "tool_discovery"),
            "task_scope": (TaskScopeConfig, "task_scope"),
            "heartbeat": (HeartbeatConfig, "heartbeat"),
            "validation": (ValidationConfig, "validation"),
            "forgetting": (ForgettingConfig, "forgetting"),
            "predictive": (PredictiveConfig, "predictive"),
            "distillation": (DistillationConfig, "distillation"),
            "multimodal": (MultiModalConfig, "multimodal"),
            "sharing": (SharingConfig, "sharing"),
            "adversarial": (AdversarialConfig, "adversarial"),
            "safety": (SafetyMnemosyneConfig, "safety"),
            "identity": (IdentityConfig, "identity"),
        }
        for key, (cls, attr) in feature_map.items():
            if key in mn:
                setattr(mc, attr, _build_dataclass(cls, mn[key]))

    # Parse obsidian config
    if "obsidian" in raw:
        config.obsidian = _build_dataclass(ObsidianConfig, raw["obsidian"])

    config.base_dir = config_path.parent.parent
    return config
