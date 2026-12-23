"""Core domain models across SentinelScale's 6-component closed-loop architecture.

Implements exact schemas defined in the IEEE Report:
- Table 2: Eight multi-domain operational telemetry signals
- Eq. (1)-(2) & Fig. 2: Composite Risk Score & Low/Medium/High/Critical bands
- Listing 1: Validated YAML Action Plan Schema
- Table 3: Qdrant Vector Collection Schema (`incident_memory`)
- Table 4: Threat Model (T1-T5) guardrail verdict structure
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


SIGNAL_NAMES: tuple[str, ...] = (
    "p95_latency_ms",
    "error_rate_5xx",
    "queue_depth",
    "cpu_utilization",
    "memory_utilization",
    "pod_restart_count",
    "node_not_ready_events",
    "throttling_events",
)


class RiskBand(str, Enum):
    """Risk classification bands per Section III-C and Figure 2(b)."""

    LOW = "LOW"            # R_bar(t) < 0.30
    MEDIUM = "MEDIUM"      # 0.30 <= R_bar(t) < 0.60
    HIGH = "HIGH"          # 0.60 <= R_bar(t) <= 0.80
    CRITICAL = "CRITICAL"  # R_bar(t) > 0.80


class ActionType(str, Enum):
    """Candidate action types per Listing 1 (MVP allows `scale` only)."""

    SCALE = "scale"
    MIGRATE = "migrate"
    REROUTE = "reroute"


class IncidentOutcome(str, Enum):
    """Action-outcome states stored in Qdrant (`incident_memory`, Table 3)."""

    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    REJECTED_BY_GUARDRAIL = "rejected_by_guardrail"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class TargetResource:
    """Kubernetes resource targeted by telemetry monitoring and scaling plans."""

    kind: str = "Deployment"
    name: str = "demo-service"
    namespace: str = "default"

    def key(self) -> str:
        return f"{self.namespace}/{self.kind}/{self.name}"

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "name": self.name, "namespace": self.namespace}


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Eight-signal operational snapshot collected every 15 seconds (FR-1)."""

    p95_latency_ms: float
    error_rate_5xx: float
    queue_depth: float
    cpu_utilization: float
    memory_utilization: float
    pod_restart_count: float
    node_not_ready_events: float
    throttling_events: float
    current_replicas: int = 2
    timestamp: str = field(default_factory=utc_now_iso)
    target: TargetResource = field(default_factory=TargetResource)

    def signal_map(self) -> dict[str, float]:
        return {
            "p95_latency_ms": float(self.p95_latency_ms),
            "error_rate_5xx": float(self.error_rate_5xx),
            "queue_depth": float(self.queue_depth),
            "cpu_utilization": float(self.cpu_utilization),
            "memory_utilization": float(self.memory_utilization),
            "pod_restart_count": float(self.pod_restart_count),
            "node_not_ready_events": float(self.node_not_ready_events),
            "throttling_events": float(self.throttling_events),
        }

    def get_metric(self, metric_name: str) -> float:
        aliases = {
            "error_rate": "error_rate_5xx",
            "http_5xx": "error_rate_5xx",
            "p95_latency": "p95_latency_ms",
            "latency_p95": "p95_latency_ms",
            "cpu": "cpu_utilization",
            "memory": "memory_utilization",
            "restarts": "pod_restart_count",
            "node_not_ready": "node_not_ready_events",
            "throttling": "throttling_events",
        }
        canonical = aliases.get(metric_name, metric_name)
        signals = self.signal_map()
        if canonical not in signals:
            raise KeyError(f"Unknown telemetry metric '{metric_name}'")
        return signals[canonical]


@dataclass(frozen=True)
class RiskAssessment:
    """Output of the Composite Risk Score formulation (Section III-C, FR-2)."""

    normalized_signals: dict[str, float]
    instantaneous_risk: float
    smoothed_risk: float
    band: RiskBand
    previous_band: RiskBand
    should_trigger: bool
    elevated_signals: list[str]
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class ActionParameters:
    replicas_delta: int
    max_surge: str = "25%"


@dataclass(frozen=True)
class ActionConstraints:
    max_change_per_action: int = 3
    cooldown_seconds: int = 300


@dataclass(frozen=True)
class RollbackCondition:
    metric: str = "error_rate_5xx"
    threshold: float = 0.05


@dataclass(frozen=True)
class ActionPlan:
    """Structured, explainable YAML Action Plan matching Listing 1 (FR-4)."""

    action_type: str
    target: TargetResource
    parameters: ActionParameters
    constraints: ActionConstraints
    rollback_condition: RollbackCondition
    rationale: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=utc_now_iso)
    planner_source: str = "rule_fallback"
    planning_latency_seconds: float = 0.0

    def to_yaml_dict(self) -> dict[str, Any]:
        """Convert to exact Listing 1 `action_plan:` dictionary hierarchy."""
        return {
            "action_plan": {
                "id": self.id,
                "timestamp": self.timestamp,
                "action_type": self.action_type,
                "target": {
                    "kind": self.target.kind,
                    "name": self.target.name,
                    "namespace": self.target.namespace,
                },
                "parameters": {
                    "replicas_delta": self.parameters.replicas_delta,
                    "max_surge": self.parameters.max_surge,
                },
                "constraints": {
                    "max_change_per_action": self.constraints.max_change_per_action,
                    "cooldown_seconds": self.constraints.cooldown_seconds,
                },
                "rollback_condition": {
                    "metric": self.rollback_condition.metric,
                    "threshold": self.rollback_condition.threshold,
                },
                "rationale": self.rationale,
            }
        }


@dataclass(frozen=True)
class GuardrailDecision:
    """Verdict emitted by the Policy & Guardrail Validator (FR-5, FR-6, Table 4)."""

    approved: bool
    reason: str
    threat_category: str | None = None  # e.g., "T1", "T2", "T3", "T5"
    actions_in_last_hour: int = 0
    cooldown_remaining_seconds: float = 0.0
    checks_passed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CanaryExecutionResult:
    """Outcome of incremental 50% canary scaling and observation (FR-7, Threat T4)."""

    outcome: IncidentOutcome
    initial_replicas: int
    canary_replicas: int
    final_replicas: int
    canary_delta: int
    total_requested_delta: int
    observed_metric_name: str
    observed_metric_value: float
    rollback_threshold: float
    rolled_back: bool
    mttr_seconds: float
    detail: str
    post_snapshot: TelemetrySnapshot | None = None


@dataclass(frozen=True)
class IncidentMemoryRecord:
    """Episodic operational memory record stored in Qdrant (`incident_memory`, Table 3)."""

    id: str
    vector: list[float]
    timestamp: str
    target: dict[str, str]
    risk_score: float
    risk_band: str
    normalized_signals: dict[str, float]
    action_plan: dict[str, Any]
    outcome: IncidentOutcome
    post_metrics: dict[str, Any]
    similarity_score: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        data = asdict(self)
        data["outcome"] = self.outcome.value
        data.pop("vector", None)
        data.pop("similarity_score", None)
        return data
