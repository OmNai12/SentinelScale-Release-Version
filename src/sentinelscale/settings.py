"""Centralized settings configuration loader (NFR-6: Config-Driven Extensibility).

Loads defaults matching Table 2, Figure 2, and Table 4 of the SentinelScale IEEE
Report, merges `configs/sentinelscale.yaml` if provided, and applies `SENTINELSCALE_*`
environment variable overrides for seamless Minikube, Qdrant, Prometheus, and Ollama plug-in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

from sentinelscale.yaml_compat import safe_load_yaml


@dataclass(frozen=True)
class SignalThresholdConfig:
    category: str
    weight: float
    min_threshold: float
    max_threshold: float


def default_signal_configs() -> dict[str, SignalThresholdConfig]:
    """Default signal weights and thresholds matching Table 2 (Sum = 1.00)."""
    return {
        "p95_latency_ms": SignalThresholdConfig("performance", 0.20, 50.0, 400.0),
        "error_rate_5xx": SignalThresholdConfig("performance", 0.20, 0.001, 0.05),
        "queue_depth": SignalThresholdConfig("performance", 0.10, 2.0, 60.0),
        "cpu_utilization": SignalThresholdConfig("health", 0.15, 0.35, 0.90),
        "memory_utilization": SignalThresholdConfig("health", 0.10, 0.40, 0.90),
        "pod_restart_count": SignalThresholdConfig("reliability", 0.10, 0.0, 5.0),
        "node_not_ready_events": SignalThresholdConfig("reliability", 0.10, 0.0, 2.0),
        "throttling_events": SignalThresholdConfig("health", 0.05, 0.0, 25.0),
    }


@dataclass(frozen=True)
class RiskBandConfig:
    medium_threshold: float = 0.30
    high_threshold: float = 0.60
    critical_threshold: float = 0.80


@dataclass(frozen=True)
class GuardrailConfig:
    allowed_action_types: tuple[str, ...] = ("scale",)
    allowed_namespaces: tuple[str, ...] = ("default", "sentinelscale-demo", "production")
    allowed_kinds: tuple[str, ...] = ("Deployment", "StatefulSet")
    min_replicas: int = 1
    max_replicas: int = 12
    max_change_per_action: int = 3
    max_actions_per_hour: int = 6
    cooldown_seconds: int = 300
    enable_direction_dampening: bool = True


@dataclass(frozen=True)
class CanaryConfig:
    canary_fraction: float = 0.50
    observation_window_seconds: float = 10.0
    default_rollback_metric: str = "error_rate_5xx"
    default_rollback_threshold: float = 0.05


@dataclass(frozen=True)
class KubernetesConnectionConfig:
    """[PLUG-IN POINT 1] Local Minikube or GKE connection settings."""

    mode: str = "mock"  # "live" | "mock"
    in_cluster: bool = False
    kubeconfig_path: str = "~/.kube/config"
    context: str = "minikube"


@dataclass(frozen=True)
class PrometheusConnectionConfig:
    """[PLUG-IN POINT 2] Prometheus HTTP API connection settings."""

    mode: str = "mock"  # "live" | "mock"
    url: str = "http://localhost:9090"
    timeout_seconds: float = 4.0


@dataclass(frozen=True)
class QdrantConnectionConfig:
    """[PLUG-IN POINT 3] Local Qdrant RAG store connection settings."""

    backend: str = "memory"  # "qdrant" | "faiss" | "memory"
    url: str = "http://localhost:6333"
    api_key: str = ""
    collection_name: str = "incident_memory"
    vector_dim: int = 16
    top_k: int = 3
    embedding_backend: str = "local_hybrid"  # "local_hybrid" | "sentence_transformers" | "ollama"
    embedding_model: str = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class PlannerConnectionConfig:
    """[PLUG-IN POINT 4] CrewAI + Local Ollama (Llama 3.1) connection settings."""

    mode: str = "crewai_ollama"  # "crewai_ollama" | "ollama_http" | "rule_only"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    timeout_seconds: float = 5.0
    temperature: float = 0.1


@dataclass(frozen=True)
class ControllerConfig:
    poll_interval_seconds: int = 15
    rolling_window_size: int = 3
    target_namespace: str = "default"
    target_kind: str = "Deployment"
    target_name: str = "demo-service"
    hitl_require_approval_on_critical: bool = False
    hitl_webhook_url: str = ""


@dataclass(frozen=True)
class SentinelScaleSettings:
    """Master settings object uniting all six modules and external connectors."""

    controller: ControllerConfig = field(default_factory=ControllerConfig)
    signals: dict[str, SignalThresholdConfig] = field(default_factory=default_signal_configs)
    risk_bands: RiskBandConfig = field(default_factory=RiskBandConfig)
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)
    canary: CanaryConfig = field(default_factory=CanaryConfig)
    kubernetes: KubernetesConnectionConfig = field(default_factory=KubernetesConnectionConfig)
    prometheus: PrometheusConnectionConfig = field(default_factory=PrometheusConnectionConfig)
    qdrant: QdrantConnectionConfig = field(default_factory=QdrantConnectionConfig)
    planner: PlannerConnectionConfig = field(default_factory=PlannerConnectionConfig)

    def validate(self) -> None:
        total_weight = sum(cfg.weight for cfg in self.signals.values())
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Signal weights must sum to 1.00; got {total_weight:.4f}")
        for name, cfg in self.signals.items():
            if cfg.max_threshold <= cfg.min_threshold:
                raise ValueError(
                    f"Signal '{name}' max_threshold ({cfg.max_threshold}) "
                    f"must exceed min_threshold ({cfg.min_threshold})"
                )
        if not (
            0.0
            < self.risk_bands.medium_threshold
            < self.risk_bands.high_threshold
            < self.risk_bands.critical_threshold
            < 1.0
        ):
            raise ValueError("Risk band thresholds must satisfy 0 < medium < high < critical < 1")


def load_settings(config_path: str | Path | None = None) -> SentinelScaleSettings:
    """Load settings from YAML file (if found) and apply SENTINELSCALE_* env overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        raw = safe_load_yaml(path.read_text(encoding="utf-8")) or {}
    else:
        default_path = Path("configs/sentinelscale.yaml")
        if default_path.exists():
            raw = safe_load_yaml(default_path.read_text(encoding="utf-8")) or {}

    ctrl_raw = raw.get("controller", {})
    controller = ControllerConfig(
        poll_interval_seconds=int(ctrl_raw.get("poll_interval_seconds", 15)),
        rolling_window_size=int(ctrl_raw.get("rolling_window_size", 3)),
        target_namespace=os.getenv(
            "SENTINELSCALE_TARGET_NAMESPACE", str(ctrl_raw.get("target_namespace", "default"))
        ),
        target_kind=str(ctrl_raw.get("target_kind", "Deployment")),
        target_name=os.getenv(
            "SENTINELSCALE_TARGET_DEPLOYMENT", str(ctrl_raw.get("target_name", "demo-service"))
        ),
        hitl_require_approval_on_critical=bool(
            ctrl_raw.get("hitl_require_approval_on_critical", False)
        ),
        hitl_webhook_url=os.getenv(
            "SENTINELSCALE_HITL_WEBHOOK_URL", str(ctrl_raw.get("hitl_webhook_url", ""))
        ),
    )

    signals = default_signal_configs()
    if "signals" in raw and isinstance(raw["signals"], dict):
        signals = {}
        for name, scfg in raw["signals"].items():
            signals[name] = SignalThresholdConfig(
                category=str(scfg["category"]),
                weight=float(scfg["weight"]),
                min_threshold=float(scfg["min_threshold"]),
                max_threshold=float(scfg["max_threshold"]),
            )

    rb_raw = raw.get("risk_bands", {})
    risk_bands = RiskBandConfig(
        medium_threshold=float(rb_raw.get("medium_threshold", 0.30)),
        high_threshold=float(rb_raw.get("high_threshold", 0.60)),
        critical_threshold=float(rb_raw.get("critical_threshold", 0.80)),
    )

    gr_raw = raw.get("guardrails", {})
    guardrails = GuardrailConfig(
        allowed_action_types=tuple(gr_raw.get("allowed_action_types", ["scale"])),
        allowed_namespaces=tuple(
            gr_raw.get("allowed_namespaces", ["default", "sentinelscale-demo", "production"])
        ),
        allowed_kinds=tuple(gr_raw.get("allowed_kinds", ["Deployment", "StatefulSet"])),
        min_replicas=int(gr_raw.get("min_replicas", 1)),
        max_replicas=int(gr_raw.get("max_replicas", 12)),
        max_change_per_action=int(gr_raw.get("max_change_per_action", 3)),
        max_actions_per_hour=int(gr_raw.get("max_actions_per_hour", 6)),
        cooldown_seconds=int(gr_raw.get("cooldown_seconds", 300)),
        enable_direction_dampening=bool(gr_raw.get("enable_direction_dampening", True)),
    )

    can_raw = raw.get("canary", {})
    canary = CanaryConfig(
        canary_fraction=float(can_raw.get("canary_fraction", 0.50)),
        observation_window_seconds=float(can_raw.get("observation_window_seconds", 10.0)),
        default_rollback_metric=str(can_raw.get("default_rollback_metric", "error_rate_5xx")),
        default_rollback_threshold=float(can_raw.get("default_rollback_threshold", 0.05)),
    )

    k8s_raw = raw.get("kubernetes", {})
    kubernetes = KubernetesConnectionConfig(
        mode=os.getenv("SENTINELSCALE_K8S_MODE", str(k8s_raw.get("mode", "mock"))),
        in_cluster=bool(k8s_raw.get("in_cluster", False)),
        kubeconfig_path=os.getenv(
            "SENTINELSCALE_KUBECONFIG", str(k8s_raw.get("kubeconfig_path", "~/.kube/config"))
        ),
        context=os.getenv("SENTINELSCALE_K8S_CONTEXT", str(k8s_raw.get("context", "minikube"))),
    )

    prom_raw = raw.get("prometheus", {})
    prometheus = PrometheusConnectionConfig(
        mode=os.getenv("SENTINELSCALE_TELEMETRY_MODE", str(prom_raw.get("mode", "mock"))),
        url=os.getenv(
            "SENTINELSCALE_PROMETHEUS_URL", str(prom_raw.get("url", "http://localhost:9090"))
        ),
        timeout_seconds=float(prom_raw.get("timeout_seconds", 4.0)),
    )

    qd_raw = raw.get("qdrant", {})
    qdrant = QdrantConnectionConfig(
        backend=os.getenv("SENTINELSCALE_RAG_BACKEND", str(qd_raw.get("backend", "memory"))),
        url=os.getenv("SENTINELSCALE_QDRANT_URL", str(qd_raw.get("url", "http://localhost:6333"))),
        api_key=os.getenv("SENTINELSCALE_QDRANT_API_KEY", str(qd_raw.get("api_key", ""))),
        collection_name=os.getenv(
            "SENTINELSCALE_QDRANT_COLLECTION",
            str(qd_raw.get("collection_name", "incident_memory")),
        ),
        vector_dim=int(qd_raw.get("vector_dim", 16)),
        top_k=int(qd_raw.get("top_k", 3)),
        embedding_backend=os.getenv(
            "SENTINELSCALE_EMBEDDING_BACKEND", str(qd_raw.get("embedding_backend", "local_hybrid"))
        ),
        embedding_model=str(qd_raw.get("embedding_model", "all-MiniLM-L6-v2")),
    )

    pl_raw = raw.get("planner", {})
    planner = PlannerConnectionConfig(
        mode=os.getenv(
            "SENTINELSCALE_PLANNER_MODE", str(pl_raw.get("mode", "crewai_ollama"))
        ),
        ollama_base_url=os.getenv(
            "SENTINELSCALE_OLLAMA_BASE_URL",
            str(pl_raw.get("ollama_base_url", "http://localhost:11434")),
        ),
        ollama_model=os.getenv(
            "SENTINELSCALE_OLLAMA_MODEL", str(pl_raw.get("ollama_model", "llama3.1"))
        ),
        timeout_seconds=float(
            os.getenv(
                "SENTINELSCALE_LLM_TIMEOUT_SECONDS", str(pl_raw.get("timeout_seconds", 5.0))
            )
        ),
        temperature=float(pl_raw.get("temperature", 0.1)),
    )

    settings = SentinelScaleSettings(
        controller=controller,
        signals=signals,
        risk_bands=risk_bands,
        guardrails=guardrails,
        canary=canary,
        kubernetes=kubernetes,
        prometheus=prometheus,
        qdrant=qdrant,
        planner=planner,
    )
    settings.validate()
    return settings
