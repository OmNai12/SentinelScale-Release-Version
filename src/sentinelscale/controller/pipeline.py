"""12-Step Safety-First Decision Pipeline (Section III-E, Figure 3 & Listing 2).

Orchestrates all six SentinelScale modules on a continuous 15-second tick:
  Step  1: Collect 8-signal Telemetry
  Step  2: Compute Smoothed Composite Risk Score R_bar(t)
  Step  3: Risk Gate (R_bar(t) >= 0.30?)
  Step  4: Retrieve Top-k Similar Incidents from Qdrant RAG Memory
  Step  5: Generate YAML Action Plan (CrewAI + Ollama Llama 3.1 / Rule Fallback)
  Step  6: Validate Strict YAML Schema (Threat T3)
  Step  7: Validate Policy Bounds, Allowlists, 6/hr Rate Cap & 300s Cooldown (T1, T2, T5)
  Step  8: Optional Human-in-the-Loop (HITL) Approval Check for Critical Band
  Step  9: Canary Rollout (Apply 50% replicas_delta)
  Step 10: Observe Rollback Condition Metric over Observation Window
  Step 11: Evaluate Health -> (11b) Automatic Rollback on Breach (Threat T4)
  Step 12: Commit Remaining Delta & Persist Action-Outcome Vector to Qdrant
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Callable
import urllib.request

from sentinelscale.execution.canary import (
    CanaryExecutionEngine,
    FakeKubernetesScaleClient,
    KubernetesScaleClient,
    LiveKubernetesScaleClient,
)
from sentinelscale.feedback.store import (
    IncidentMemoryStore,
    create_incident_store,
    seed_reference_incidents,
)
from sentinelscale.guardrails.validator import GuardrailValidator
from sentinelscale.models import (
    ActionPlan,
    CanaryExecutionResult,
    GuardrailDecision,
    IncidentMemoryRecord,
    IncidentOutcome,
    RiskAssessment,
    RiskBand,
    TargetResource,
    TelemetrySnapshot,
)
from sentinelscale.planner.agent import AgenticPlanner, PlanDraft
from sentinelscale.risk.scorer import CompositeRiskScorer
from sentinelscale.settings import SentinelScaleSettings, load_settings
from sentinelscale.telemetry.collector import (
    FakeTelemetryProvider,
    PrometheusKubernetesCollector,
    TelemetryProvider,
)


def _fmt_mmss(elapsed_seconds: float) -> str:
    total = max(0, int(round(elapsed_seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


@dataclass
class TickReport:
    """Complete structured record of a single 15-second controller cycle."""

    tick_index: int
    snapshot: TelemetrySnapshot
    risk: RiskAssessment
    triggered: bool
    similar_incidents: list[IncidentMemoryRecord] = field(default_factory=list)
    plan_draft: PlanDraft | None = None
    validated_plan: ActionPlan | None = None
    guardrail_decision: GuardrailDecision | None = None
    execution_result: CanaryExecutionResult | None = None
    memory_record: IncidentMemoryRecord | None = None
    hitl_deferred: bool = False
    trace_lines: list[str] = field(default_factory=list)


class SentinelScaleController:
    """Closed-loop autonomous scaling controller unifying all six SentinelScale modules."""

    def __init__(
        self,
        settings: SentinelScaleSettings,
        telemetry: TelemetryProvider,
        risk_scorer: CompositeRiskScorer,
        planner: AgenticPlanner,
        guardrails: GuardrailValidator,
        k8s_client: KubernetesScaleClient,
        execution_engine: CanaryExecutionEngine,
        incident_store: IncidentMemoryStore,
        hitl_approver: Callable[[ActionPlan, RiskAssessment], bool] | None = None,
    ) -> None:
        self.settings = settings
        self.telemetry = telemetry
        self.risk_scorer = risk_scorer
        self.planner = planner
        self.guardrails = guardrails
        self.k8s_client = k8s_client
        self.execution_engine = execution_engine
        self.incident_store = incident_store
        self._hitl_approver = hitl_approver
        self._tick_counter = 0
        self._virtual_elapsed_seconds = 0.0

    def target_resource(self) -> TargetResource:
        return TargetResource(
            kind=self.settings.controller.target_kind,
            name=self.settings.controller.target_name,
            namespace=self.settings.controller.target_namespace,
        )

    def _check_hitl_approval(self, plan: ActionPlan, risk: RiskAssessment) -> bool:
        """Step 8: Optional Human-in-the-Loop (HITL) webhook approval for Critical band."""
        if (
            not self.settings.controller.hitl_require_approval_on_critical
            or risk.band != RiskBand.CRITICAL
        ):
            return True
        if self._hitl_approver is not None:
            return bool(self._hitl_approver(plan, risk))
        webhook = self.settings.controller.hitl_webhook_url
        if not webhook:
            return False
        payload = json.dumps(
            {
                "event": "sentinelscale.critical_approval_requested",
                "risk_score": risk.smoothed_risk,
                "risk_band": risk.band.value,
                "action_plan": plan.to_yaml_dict(),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            webhook,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return bool(body.get("approved", False))
        except Exception:
            return False

    def run_single_tick(
        self, target: TargetResource | None = None, log_callback: Callable[[str], None] | None = None
    ) -> TickReport:
        """Execute one full 12-step decision cycle and emit audited Listing 2 trace lines."""
        active_target = target or self.target_resource()
        t_offset = self._virtual_elapsed_seconds
        self._tick_counter += 1
        lines: list[str] = []

        def emit(offset_sec: float, msg: str) -> None:
            line = f"[{_fmt_mmss(offset_sec)}] {msg}"
            lines.append(line)
            if log_callback is not None:
                log_callback(line)

        # Step 1 & 2: Collect 8-signal telemetry and compute smoothed composite risk R_bar(t)
        snapshot = self.telemetry.collect(active_target)
        risk = self.risk_scorer.evaluate(snapshot)
        emit(
            t_offset,
            f"Telemetry: p95={snapshot.p95_latency_ms:.0f}ms "
            f"err={snapshot.error_rate_5xx * 100:.1f}% "
            f"q={snapshot.queue_depth:.0f} "
            f"cpu={snapshot.cpu_utilization * 100:.0f}% | "
            f"R(t)={risk.smoothed_risk:.2f} [{risk.band.value}]",
        )

        # Step 3: Risk Gate (R_bar(t) >= 0.30?)
        if not risk.should_trigger:
            self._virtual_elapsed_seconds += self.settings.controller.poll_interval_seconds
            return TickReport(
                tick_index=self._tick_counter,
                snapshot=snapshot,
                risk=risk,
                triggered=False,
                trace_lines=lines,
            )

        # Step 4: Retrieve top-k similar past incidents from Qdrant (`incident_memory`)
        similar = self.incident_store.retrieve_similar(
            risk=risk,
            target=active_target,
            top_k=self.settings.qdrant.top_k,
        )
        if similar:
            top_score = similar[0].similarity_score
            emit(
                t_offset + 1.0,
                f"RAGStore: retrieved {len(similar)} similar past incidents (top_score={top_score:.2f})",
            )
        else:
            emit(t_offset + 1.0, "RAGStore: 0 prior incidents in collection (cold start)")

        # Step 5: Generate structured YAML action_plan (CrewAI + Ollama / Rule fallback)
        draft = self.planner.generate_plan(snapshot, risk, similar)
        plan_time = t_offset + 1.0 + max(0.5, draft.latency_seconds)

        # Step 6 & 7: Strict YAML Schema Validation (T3) + Policy, Bounds, Rate & Cooldown (T1, T2, T5)
        current_replicas = self.k8s_client.get_replicas(active_target)
        plan, decision = self.guardrails.validate(
            raw_yaml=draft.raw_yaml,
            current_replicas=current_replicas,
            default_namespace=active_target.namespace,
            planner_source=draft.planner_source,
            latency_seconds=draft.latency_seconds,
        )

        if plan is not None:
            emit(
                plan_time,
                f"Planner ({draft.planner_source}, {draft.latency_seconds:.2f}s) emitted YAML plan:\n"
                f"  action_plan:\n"
                f"    action_type: {plan.action_type}\n"
                f"    target: {{ kind: {plan.target.kind}, name: {plan.target.name}, namespace: {plan.target.namespace} }}\n"
                f"    parameters: {{ replicas_delta: {plan.parameters.replicas_delta}, max_surge: {plan.parameters.max_surge} }}\n"
                f"    constraints: {{ max_change_per_action: {plan.constraints.max_change_per_action}, cooldown_seconds: {plan.constraints.cooldown_seconds} }}\n"
                f"    rollback_condition: {{ metric: {plan.rollback_condition.metric}, threshold: {plan.rollback_condition.threshold} }}\n"
                f"    rationale: \"{plan.rationale}\"",
            )
        else:
            emit(
                plan_time,
                f"Planner ({draft.planner_source}, {draft.latency_seconds:.2f}s) emitted non-conforming output",
            )

        if not decision.approved or plan is None:
            emit(
                plan_time,
                f"Guardrails: BLOCKED [{decision.threat_category}] — {decision.reason}",
            )
            rejected_payload = (
                plan.to_yaml_dict() if plan is not None else {"raw_yaml": draft.raw_yaml}
            )
            mem_rec = self.incident_store.record_incident(
                target=active_target,
                risk=risk,
                action_plan=rejected_payload,
                outcome=IncidentOutcome.REJECTED_BY_GUARDRAIL,
                post_metrics={
                    "threat_category": decision.threat_category,
                    "rejection_reason": decision.reason,
                },
            )
            emit(
                plan_time,
                "Feedback: persisted REJECTED_BY_GUARDRAIL outcome to Qdrant",
            )
            self._virtual_elapsed_seconds += self.settings.controller.poll_interval_seconds
            return TickReport(
                tick_index=self._tick_counter,
                snapshot=snapshot,
                risk=risk,
                triggered=True,
                similar_incidents=similar,
                plan_draft=draft,
                validated_plan=plan,
                guardrail_decision=decision,
                memory_record=mem_rec,
                trace_lines=lines,
            )

        emit(plan_time, f"Guardrails: {decision.reason}")

        # Step 8: Optional HITL approval gate for Critical risk band
        if not self._check_hitl_approval(plan, risk):
            emit(
                plan_time,
                "HITL Gate: Critical action awaiting operator sign-off; execution deferred",
            )
            self._virtual_elapsed_seconds += self.settings.controller.poll_interval_seconds
            return TickReport(
                tick_index=self._tick_counter,
                snapshot=snapshot,
                risk=risk,
                triggered=True,
                similar_incidents=similar,
                plan_draft=draft,
                validated_plan=plan,
                guardrail_decision=decision,
                hitl_deferred=True,
                trace_lines=lines,
            )

        # Steps 9, 10, 11 & 12: Canary execution, observation, commit or auto-rollback
        self.guardrails.record_execution(plan.target, plan.parameters.replicas_delta)
        exec_result = self.execution_engine.execute(plan)
        canary_time = plan_time + 1.0
        emit(canary_time, f"Canary: {exec_result.detail}")

        post_snap = exec_result.post_snapshot
        post_metrics = {
            "initial_replicas": exec_result.initial_replicas,
            "final_replicas": exec_result.final_replicas,
            "observed_metric": exec_result.observed_metric_name,
            "observed_value": exec_result.observed_metric_value,
            "mttr_seconds": exec_result.mttr_seconds,
        }
        if post_snap is not None:
            post_metrics["p95_latency_ms"] = post_snap.p95_latency_ms
            post_metrics["error_rate_5xx"] = post_snap.error_rate_5xx

        mem_rec = self.incident_store.record_incident(
            target=active_target,
            risk=risk,
            action_plan=plan,
            outcome=exec_result.outcome,
            post_metrics=post_metrics,
        )
        done_time = t_offset + self.settings.controller.poll_interval_seconds
        emit(
            done_time,
            f"Feedback: persisted {exec_result.outcome.value.upper()} outcome to Qdrant "
            f"(replicas={exec_result.initial_replicas}->{exec_result.final_replicas}, "
            f"MTTR={exec_result.mttr_seconds:.0f}s)",
        )

        self._virtual_elapsed_seconds += self.settings.controller.poll_interval_seconds
        return TickReport(
            tick_index=self._tick_counter,
            snapshot=snapshot,
            risk=risk,
            triggered=True,
            similar_incidents=similar,
            plan_draft=draft,
            validated_plan=plan,
            guardrail_decision=decision,
            execution_result=exec_result,
            memory_record=mem_rec,
            trace_lines=lines,
        )

    def run_loop(
        self,
        max_ticks: int | None = None,
        sleep_between_ticks: bool = True,
        log_callback: Callable[[str], None] | None = print,
    ) -> list[TickReport]:
        """Run continuous 15-second closed-loop control until interrupted or max_ticks reached."""
        reports: list[TickReport] = []
        tick = 0
        while max_ticks is None or tick < max_ticks:
            tick += 1
            report = self.run_single_tick(log_callback=log_callback)
            reports.append(report)
            if sleep_between_ticks and (max_ticks is None or tick < max_ticks):
                time.sleep(self.settings.controller.poll_interval_seconds)
        return reports


def build_controller_from_settings(
    settings: SentinelScaleSettings | None = None,
    telemetry_override: TelemetryProvider | None = None,
    k8s_override: KubernetesScaleClient | None = None,
    seed_memory: bool = True,
    fast_simulation_sleep: bool = False,
) -> SentinelScaleController:
    """Wire all six SentinelScale modules from centralized settings."""
    cfg = settings or load_settings()

    if k8s_override is not None:
        k8s_client = k8s_override
    elif cfg.kubernetes.mode.lower() == "live":
        k8s_client = LiveKubernetesScaleClient(cfg.kubernetes)
    else:
        k8s_client = FakeKubernetesScaleClient(initial_replicas=2)

    if telemetry_override is not None:
        telemetry = telemetry_override
    elif cfg.prometheus.mode.lower() == "live":
        telemetry = PrometheusKubernetesCollector(cfg.prometheus, cfg.kubernetes)
    else:
        telemetry = FakeTelemetryProvider(replica_reader=k8s_client.get_replicas)

    risk_scorer = CompositeRiskScorer(
        signal_configs=cfg.signals,
        band_config=cfg.risk_bands,
        window_size=cfg.controller.rolling_window_size,
    )
    planner = AgenticPlanner(
        config=cfg.planner,
        guardrails=cfg.guardrails,
        canary=cfg.canary,
    )
    guardrails = GuardrailValidator(config=cfg.guardrails)
    incident_store = create_incident_store(
        cfg.qdrant, ollama_base_url=cfg.planner.ollama_base_url
    )
    if cfg.qdrant.backend.lower() == "qdrant":
        incident_store.ensure_collection()
    elif seed_memory and incident_store.count() == 0:
        seed_reference_incidents(
            incident_store,
            TargetResource(
                kind=cfg.controller.target_kind,
                name=cfg.controller.target_name,
                namespace=cfg.controller.target_namespace,
            ),
        )

    sleep_fn = (lambda _sec: None) if fast_simulation_sleep else time.sleep
    execution_engine = CanaryExecutionEngine(
        k8s_client=k8s_client,
        telemetry_provider=telemetry,
        config=cfg.canary,
        sleep_fn=sleep_fn,
    )

    return SentinelScaleController(
        settings=cfg,
        telemetry=telemetry,
        risk_scorer=risk_scorer,
        planner=planner,
        guardrails=guardrails,
        k8s_client=k8s_client,
        execution_engine=execution_engine,
        incident_store=incident_store,
    )
