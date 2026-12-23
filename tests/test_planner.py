"""Unit tests for Module 3: Agentic Planner & Deterministic Rule Fallback (FR-4, FR-8)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.guardrails.validator import parse_and_validate_yaml_schema
from sentinelscale.models import (
    IncidentMemoryRecord,
    IncidentOutcome,
    RiskAssessment,
    RiskBand,
    TargetResource,
    TelemetrySnapshot,
)
from sentinelscale.planner.agent import (
    AgenticPlanner,
    DeterministicRulePlanner,
    extract_yaml_block,
)
from sentinelscale.planner.prompts import build_sre_planning_prompt
from sentinelscale.settings import GuardrailConfig, PlannerConnectionConfig


def _spike_snapshot_and_risk(band: RiskBand = RiskBand.MEDIUM) -> tuple[TelemetrySnapshot, RiskAssessment]:
    snap = TelemetrySnapshot(320.0, 0.022, 42.0, 0.68, 0.58, 0.0, 0.0, 4.0, current_replicas=2)
    score = {"MEDIUM": 0.52, "HIGH": 0.72, "CRITICAL": 0.88}[band.value]
    risk = RiskAssessment(
        normalized_signals={
            "p95_latency_ms": 0.77,
            "error_rate_5xx": 0.43,
            "queue_depth": 0.69,
            "cpu_utilization": 0.60,
            "memory_utilization": 0.36,
            "pod_restart_count": 0.0,
            "node_not_ready_events": 0.0,
            "throttling_events": 0.16,
        },
        instantaneous_risk=score,
        smoothed_risk=score,
        band=band,
        previous_band=RiskBand.LOW,
        should_trigger=True,
        elevated_signals=["p95_latency_ms", "error_rate_5xx", "queue_depth", "cpu_utilization"],
    )
    return snap, risk


class TestAgenticPlanner(unittest.TestCase):
    def test_extract_yaml_block_strips_markdown_fences(self) -> None:
        raw = "Here is the plan:\n```yaml\naction_plan:\n  action_type: scale\n```\nDone."
        self.assertEqual(extract_yaml_block(raw), "action_plan:\n  action_type: scale")

    def test_extract_yaml_block_strips_leading_prose(self) -> None:
        raw = "Analysis complete.\naction_plan:\n  action_type: scale"
        self.assertTrue(extract_yaml_block(raw).startswith("action_plan:"))

    def test_sre_prompt_includes_telemetry_rag_and_policy_bounds(self) -> None:
        snap, risk = _spike_snapshot_and_risk()
        prompt = build_sre_planning_prompt(snap, risk, [], GuardrailConfig())
        self.assertIn("demo-service", prompt)
        self.assertIn("p95_latency_ms: 320.0", prompt)
        self.assertIn("max_change_per_action: 3", prompt)
        self.assertIn("action_plan:", prompt)

    def test_deterministic_rule_planner_emits_schema_valid_yaml(self) -> None:
        snap, risk = _spike_snapshot_and_risk(RiskBand.MEDIUM)
        planner = DeterministicRulePlanner()
        draft = planner.generate_plan(snap, risk)
        plan, decision = parse_and_validate_yaml_schema(draft.raw_yaml)
        self.assertTrue(decision.approved)
        assert plan is not None
        self.assertEqual(plan.action_type, "scale")
        self.assertEqual(plan.parameters.replicas_delta, 2)
        self.assertIn("p95=320ms > 200ms", plan.rationale)

    def test_rule_planner_scales_more_aggressively_on_critical_band(self) -> None:
        snap, risk = _spike_snapshot_and_risk(RiskBand.CRITICAL)
        draft = DeterministicRulePlanner().generate_plan(snap, risk)
        plan, _ = parse_and_validate_yaml_schema(draft.raw_yaml)
        assert plan is not None
        self.assertEqual(plan.parameters.replicas_delta, 3)

    def test_rule_planner_adapts_downward_after_prior_qdrant_rollback(self) -> None:
        snap, risk = _spike_snapshot_and_risk(RiskBand.MEDIUM)
        rolled_back_inc = IncidentMemoryRecord(
            id="inc-rb",
            vector=[0.1] * 16,
            timestamp="2026-12-23T00:00:00Z",
            target=TargetResource().to_dict(),
            risk_score=0.51,
            risk_band="MEDIUM",
            normalized_signals=risk.normalized_signals,
            action_plan={"action_plan": {"parameters": {"replicas_delta": 2}}},
            outcome=IncidentOutcome.ROLLED_BACK,
            post_metrics={},
            similarity_score=0.92,
        )
        draft = DeterministicRulePlanner().generate_plan(snap, risk, [rolled_back_inc])
        plan, _ = parse_and_validate_yaml_schema(draft.raw_yaml)
        assert plan is not None
        self.assertEqual(plan.parameters.replicas_delta, 1)
        self.assertIn("prior rollback", plan.rationale)

    def test_agentic_planner_uses_injected_llm_yaml_output(self) -> None:
        synthetic_llm_yaml = """```yaml
action_plan:
  id: "llm-plan-001"
  timestamp: "2026-12-23T06:00:00Z"
  action_type: scale
  target:
    kind: Deployment
    name: demo-service
    namespace: default
  parameters:
    replicas_delta: 2
    max_surge: "25%"
  constraints:
    max_change_per_action: 3
    cooldown_seconds: 300
  rollback_condition:
    metric: error_rate_5xx
    threshold: 0.05
  rationale: "Llama 3.1 detected 3x checkout surge matching Qdrant S1 history."
```"""
        planner = AgenticPlanner(
            config=PlannerConnectionConfig(mode="ollama_http", ollama_model="llama3.1"),
            llm_callable=lambda _prompt: synthetic_llm_yaml,
        )
        snap, risk = _spike_snapshot_and_risk()
        draft = planner.generate_plan(snap, risk)
        self.assertEqual(draft.planner_source, "Ollama/llama3.1")
        plan, verdict = parse_and_validate_yaml_schema(draft.raw_yaml)
        self.assertTrue(verdict.approved)
        assert plan is not None
        self.assertIn("Llama 3.1", plan.rationale)

    def test_agentic_planner_falls_back_to_rules_when_llm_raises_connection_error(self) -> None:
        def failing_llm(_prompt: str) -> str:
            raise ConnectionError("Ollama daemon unreachable on localhost:11434")

        planner = AgenticPlanner(
            config=PlannerConnectionConfig(mode="crewai_ollama"),
            llm_callable=failing_llm,
        )
        snap, risk = _spike_snapshot_and_risk()
        draft = planner.generate_plan(snap, risk)
        self.assertEqual(draft.planner_source, "rule_fallback")
        plan, verdict = parse_and_validate_yaml_schema(draft.raw_yaml)
        self.assertTrue(verdict.approved)
        self.assertIsNotNone(plan)

    def test_agentic_planner_falls_back_on_timeout(self) -> None:
        def slow_llm(_prompt: str) -> str:
            raise TimeoutError("LLM timed out after 5.0s")

        planner = AgenticPlanner(llm_callable=slow_llm)
        snap, risk = _spike_snapshot_and_risk()
        draft = planner.generate_plan(snap, risk)
        self.assertEqual(draft.planner_source, "rule_fallback")

    def test_rule_only_mode_bypasses_network_completely(self) -> None:
        planner = AgenticPlanner(config=PlannerConnectionConfig(mode="rule_only"))
        snap, risk = _spike_snapshot_and_risk()
        draft = planner.generate_plan(snap, risk)
        self.assertEqual(draft.planner_source, "rule_fallback")


if __name__ == "__main__":
    unittest.main()
