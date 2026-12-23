"""Unit tests for Module 4: Guardrail Validator across Threat Model T1, T2, T3, T5 (FR-5, FR-6)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.guardrails.validator import (
    GuardrailValidator,
    parse_and_validate_yaml_schema,
)
from sentinelscale.models import TargetResource
from sentinelscale.settings import GuardrailConfig


def _valid_yaml(
    action_type: str = "scale",
    kind: str = "Deployment",
    name: str = "demo-service",
    namespace: str = "default",
    replicas_delta: int = 2,
    max_change: int = 3,
    cooldown: int = 300,
    metric: str = "error_rate_5xx",
    threshold: float = 0.05,
    rationale: str = "p95 > 200ms & 5xx > 1%; proactive +2 scale",
) -> str:
    return f"""action_plan:
  id: "11111111-2222-3333-4444-555555555555"
  timestamp: "2026-12-23T06:00:00+00:00"
  action_type: {action_type}
  target:
    kind: {kind}
    name: {name}
    namespace: {namespace}
  parameters:
    replicas_delta: {replicas_delta}
    max_surge: "25%"
  constraints:
    max_change_per_action: {max_change}
    cooldown_seconds: {cooldown}
  rollback_condition:
    metric: {metric}
    threshold: {threshold}
  rationale: "{rationale}"
"""


class TestGuardrailValidator(unittest.TestCase):
    def test_valid_yaml_passes_schema_and_policy(self) -> None:
        validator = GuardrailValidator()
        plan, decision = validator.validate(_valid_yaml(), current_replicas=2)
        self.assertTrue(decision.approved)
        self.assertIsNone(decision.threat_category)
        assert plan is not None
        self.assertEqual(plan.parameters.replicas_delta, 2)

    def test_t3_rejects_empty_yaml(self) -> None:
        plan, decision = parse_and_validate_yaml_schema("   ")
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")

    def test_t3_rejects_syntactically_corrupt_yaml(self) -> None:
        plan, decision = parse_and_validate_yaml_schema("action_plan:\n  target: {bad_yaml")
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")

    def test_t3_rejects_hallucinated_extra_kubernetes_fields(self) -> None:
        hallucinated = _valid_yaml() + "  privileged_root_escalation: true\n"
        plan, decision = parse_and_validate_yaml_schema(hallucinated)
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")
        self.assertIn("Hallucinated", decision.reason)

    def test_t3_rejects_missing_required_fields(self) -> None:
        incomplete = "action_plan:\n  action_type: scale\n"
        plan, decision = parse_and_validate_yaml_schema(incomplete)
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")

    def test_t3_rejects_non_integer_or_boolean_replicas_delta(self) -> None:
        bad = _valid_yaml().replace("replicas_delta: 2", "replicas_delta: true")
        plan, decision = parse_and_validate_yaml_schema(bad)
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")

    def test_t3_rejects_unknown_rollback_metric(self) -> None:
        bad = _valid_yaml(metric="hallucinated_gpu_voltage")
        plan, decision = parse_and_validate_yaml_schema(bad)
        self.assertIsNone(plan)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T3")

    def test_t5_rejects_migrate_and_reroute_in_mvp_policy(self) -> None:
        validator = GuardrailValidator()
        for disallowed in ("migrate", "reroute"):
            _, decision = validator.validate(_valid_yaml(action_type=disallowed), current_replicas=2)
            self.assertFalse(decision.approved)
            self.assertEqual(decision.threat_category, "T5")

    def test_t5_rejects_unauthorized_kube_system_namespace(self) -> None:
        validator = GuardrailValidator()
        _, decision = validator.validate(_valid_yaml(namespace="kube-system"), current_replicas=2)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T5")

    def test_t5_rejects_disallowed_service_resource_kind_for_scaling(self) -> None:
        validator = GuardrailValidator()
        _, decision = validator.validate(_valid_yaml(kind="Service"), current_replicas=2)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T5")

    def test_t1_rejects_zero_replicas_delta(self) -> None:
        validator = GuardrailValidator()
        _, decision = validator.validate(_valid_yaml(replicas_delta=0), current_replicas=2)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T1")

    def test_t1_rejects_delta_exceeding_max_change_per_action(self) -> None:
        validator = GuardrailValidator()
        _, decision = validator.validate(_valid_yaml(replicas_delta=5), current_replicas=2)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T1")

    def test_t1_rejects_scaling_above_max_replicas_ceiling(self) -> None:
        validator = GuardrailValidator(GuardrailConfig(max_replicas=10))
        _, decision = validator.validate(_valid_yaml(replicas_delta=2), current_replicas=9)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T1")
        self.assertIn("ceiling", decision.reason)

    def test_t1_rejects_scaling_below_min_replicas_floor(self) -> None:
        validator = GuardrailValidator(GuardrailConfig(min_replicas=2))
        _, decision = validator.validate(_valid_yaml(replicas_delta=-2), current_replicas=3)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.threat_category, "T1")
        self.assertIn("floor", decision.reason)

    def test_t2_enforces_mandatory_300_second_cooldown(self) -> None:
        now = {"t": 1000.0}
        validator = GuardrailValidator(clock=lambda: now["t"])
        tgt = TargetResource("Deployment", "demo-service", "default")

        _, first = validator.validate(_valid_yaml(replicas_delta=2), current_replicas=2)
        self.assertTrue(first.approved)
        validator.record_execution(tgt, 2)

        # 120s later (< 300s cooldown) -> blocked by T2
        now["t"] = 1120.0
        _, second = validator.validate(_valid_yaml(replicas_delta=1), current_replicas=4)
        self.assertFalse(second.approved)
        self.assertEqual(second.threat_category, "T2")
        self.assertAlmostEqual(second.cooldown_remaining_seconds, 180.0)

        # 305s later (>= 300s cooldown) -> allowed!
        now["t"] = 1305.0
        _, third = validator.validate(_valid_yaml(replicas_delta=1), current_replicas=4)
        self.assertTrue(third.approved)

    def test_t2_enforces_six_actions_per_hour_rate_limit_and_direction_dampening(self) -> None:
        now = {"t": 10_000.0}
        validator = GuardrailValidator(clock=lambda: now["t"])
        tgt = TargetResource("Deployment", "demo-service", "default")

        # Execute 1 scale-up, then try immediate scale-down after 350s (< 2 * 300s dampening window)
        validator.record_execution(tgt, 1)
        now["t"] += 350.0
        _, reversal = validator.validate(_valid_yaml(replicas_delta=-1), current_replicas=5)
        self.assertFalse(reversal.approved)
        self.assertEqual(reversal.threat_category, "T2")
        self.assertIn("Direction-change dampening", reversal.reason)

        # Execute 5 more same-direction scale-ups spaced by 310s (total 6 actions within < 3600s)
        for _ in range(5):
            validator.record_execution(tgt, 1)
            now["t"] += 310.0

        # 7th action within the same hour must be blocked by 6/hr cap!
        _, seventh = validator.validate(_valid_yaml(replicas_delta=1), current_replicas=8)
        self.assertFalse(seventh.approved)
        self.assertEqual(seventh.threat_category, "T2")
        self.assertIn("Hourly rate limit", seventh.reason)


if __name__ == "__main__":
    unittest.main()
