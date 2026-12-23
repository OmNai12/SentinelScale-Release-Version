"""Prompt templates conditioning CrewAI + Ollama (Llama 3.1) on live risk & Qdrant RAG memory."""

from __future__ import annotations

from sentinelscale.models import (
    IncidentMemoryRecord,
    RiskAssessment,
    TelemetrySnapshot,
)
from sentinelscale.settings import GuardrailConfig


SRE_AGENT_ROLE = "Kubernetes Fault-Aware SRE Autoscaling Planner"
SRE_AGENT_GOAL = (
    "Synthesize multi-signal telemetry and historical Qdrant incidents into a safe, "
    "minimal, schema-compliant YAML scaling action_plan with a concise rationale."
)
SRE_AGENT_BACKSTORY = (
    "You are an expert cloud reliability controller operating above Kubernetes. "
    "You never hallucinate unsupported fields, respect replica ceilings and max_change_per_action, "
    "learn from past rolled-back or rejected incidents, and output strictly valid YAML."
)


def format_rag_history(incidents: list[IncidentMemoryRecord]) -> str:
    if not incidents:
        return "No similar historical incidents found in Qdrant (`incident_memory`)."
    lines: list[str] = []
    for idx, inc in enumerate(incidents, start=1):
        ap = inc.action_plan.get("action_plan", inc.action_plan)
        params = ap.get("parameters", {})
        delta = params.get("replicas_delta", "?")
        rationale = ap.get("rationale", "N/A")
        lines.append(
            f"  {idx}. [similarity={inc.similarity_score:.2f}, outcome={inc.outcome.value}] "
            f"risk={inc.risk_score:.2f} ({inc.risk_band}), replicas_delta={delta}, "
            f"post_metrics={inc.post_metrics}, rationale=\"{rationale}\""
        )
    return "\n".join(lines)


def build_sre_planning_prompt(
    snapshot: TelemetrySnapshot,
    risk: RiskAssessment,
    similar_incidents: list[IncidentMemoryRecord],
    guardrails: GuardrailConfig,
) -> str:
    """Build grounded prompt matching Listing 1 YAML Action Plan specification."""
    rag_block = format_rag_history(similar_incidents)
    elevated_str = ", ".join(risk.elevated_signals) if risk.elevated_signals else "none"
    return f"""Analyze the Kubernetes workload degradation below and emit ONLY a valid YAML `action_plan`.

=== TARGET WORKLOAD ===
kind: {snapshot.target.kind}
name: {snapshot.target.name}
namespace: {snapshot.target.namespace}
current_replicas: {snapshot.current_replicas}

=== LIVE 8-SIGNAL TELEMETRY & COMPOSITE RISK ===
p95_latency_ms: {snapshot.p95_latency_ms:.1f} (norm={risk.normalized_signals['p95_latency_ms']:.3f})
error_rate_5xx: {snapshot.error_rate_5xx:.4f} (norm={risk.normalized_signals['error_rate_5xx']:.3f})
queue_depth: {snapshot.queue_depth:.1f} (norm={risk.normalized_signals['queue_depth']:.3f})
cpu_utilization: {snapshot.cpu_utilization:.3f} (norm={risk.normalized_signals['cpu_utilization']:.3f})
memory_utilization: {snapshot.memory_utilization:.3f} (norm={risk.normalized_signals['memory_utilization']:.3f})
pod_restart_count: {snapshot.pod_restart_count:.1f} (norm={risk.normalized_signals['pod_restart_count']:.3f})
node_not_ready_events: {snapshot.node_not_ready_events:.1f} (norm={risk.normalized_signals['node_not_ready_events']:.3f})
throttling_events: {snapshot.throttling_events:.1f} (norm={risk.normalized_signals['throttling_events']:.3f})
instantaneous_R(t): {risk.instantaneous_risk:.3f}
smoothed_R_bar(t): {risk.smoothed_risk:.3f}
active_risk_band: {risk.band.value}
elevated_signals: {elevated_str}

=== RETRIEVED QDRANT INCIDENT MEMORY (TOP-K) ===
{rag_block}

=== MANDATORY POLICY CONSTRAINTS ===
allowed_action_types: {list(guardrails.allowed_action_types)}
min_replicas: {guardrails.min_replicas}
max_replicas: {guardrails.max_replicas}
max_change_per_action: {guardrails.max_change_per_action}
cooldown_seconds: {guardrails.cooldown_seconds}

=== REQUIRED YAML OUTPUT SCHEMA (EMIT YAML ONLY, NO EXTRA PROSE) ===
action_plan:
  id: "<uuid>"
  timestamp: "{snapshot.timestamp}"
  action_type: scale
  target:
    kind: {snapshot.target.kind}
    name: {snapshot.target.name}
    namespace: {snapshot.target.namespace}
  parameters:
    replicas_delta: <integer between 1 and {guardrails.max_change_per_action}>
    max_surge: "25%"
  constraints:
    max_change_per_action: {guardrails.max_change_per_action}
    cooldown_seconds: {guardrails.cooldown_seconds}
  rollback_condition:
    metric: error_rate_5xx
    threshold: 0.05
  rationale: "<concise plain-English explanation referencing elevated signals and RAG precedent>"
"""
