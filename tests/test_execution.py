"""Unit tests for Module 5: Canary Execution & Automatic Rollback Engine (FR-7, Threat T4)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.execution.canary import (
    CanaryExecutionEngine,
    FakeKubernetesScaleClient,
    compute_canary_step,
)
from sentinelscale.models import (
    ActionConstraints,
    ActionParameters,
    ActionPlan,
    IncidentOutcome,
    RollbackCondition,
    TargetResource,
    TelemetrySnapshot,
)
from sentinelscale.settings import CanaryConfig
from sentinelscale.telemetry.collector import FakeTelemetryProvider


def _make_plan(delta: int = 2, metric: str = "error_rate_5xx", threshold: float = 0.05) -> ActionPlan:
    return ActionPlan(
        action_type="scale",
        target=TargetResource("Deployment", "demo-service", "default"),
        parameters=ActionParameters(replicas_delta=delta, max_surge="25%"),
        constraints=ActionConstraints(max_change_per_action=3, cooldown_seconds=300),
        rollback_condition=RollbackCondition(metric=metric, threshold=threshold),
        rationale="Unit test scaling plan",
    )


class TestCanaryExecutionEngine(unittest.TestCase):
    def test_compute_canary_step_positive_even_delta(self) -> None:
        self.assertEqual(compute_canary_step(2, 0.50), 1)
        self.assertEqual(compute_canary_step(4, 0.50), 2)

    def test_compute_canary_step_positive_odd_delta_rounds_up_safely(self) -> None:
        self.assertEqual(compute_canary_step(3, 0.50), 2)
        self.assertEqual(compute_canary_step(1, 0.50), 1)

    def test_compute_canary_step_negative_scale_down(self) -> None:
        self.assertEqual(compute_canary_step(-2, 0.50), -1)
        self.assertEqual(compute_canary_step(-3, 0.50), -2)

    def test_compute_canary_step_zero_returns_zero(self) -> None:
        self.assertEqual(compute_canary_step(0, 0.50), 0)

    def test_healthy_canary_commits_full_replicas_delta(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        healthy_obs = TelemetrySnapshot(160.0, 0.004, 12.0, 0.48, 0.50, 0.0, 0.0, 0.0, 3)
        telemetry = FakeTelemetryProvider([healthy_obs])
        slept: list[float] = []

        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=telemetry,
            config=CanaryConfig(canary_fraction=0.50, observation_window_seconds=10.0),
            sleep_fn=slept.append,
        )
        result = engine.execute(_make_plan(delta=2, threshold=0.05))

        self.assertEqual(result.outcome, IncidentOutcome.COMMITTED)
        self.assertFalse(result.rolled_back)
        self.assertEqual(result.initial_replicas, 2)
        self.assertEqual(result.canary_replicas, 3)
        self.assertEqual(result.final_replicas, 4)
        self.assertEqual(k8s.get_replicas(TargetResource()), 4)
        # Verify incremental two-step K8s API mutation: 2 -> 3 (canary) -> 4 (commit)
        self.assertEqual([rep for _, rep in k8s.mutation_log], [3, 4])
        self.assertEqual(slept, [10.0])

    def test_t4_breached_rollback_condition_triggers_instant_auto_rollback(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        # Post-canary 5xx error rate spikes to 12% (> 5% rollback threshold!)
        degraded_obs = TelemetrySnapshot(410.0, 0.12, 55.0, 0.75, 0.70, 2.0, 0.0, 5.0, 3)
        telemetry = FakeTelemetryProvider([degraded_obs])

        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=telemetry,
            config=CanaryConfig(canary_fraction=0.50, observation_window_seconds=5.0),
            sleep_fn=lambda _s: None,
        )
        result = engine.execute(_make_plan(delta=2, threshold=0.05))

        self.assertEqual(result.outcome, IncidentOutcome.ROLLED_BACK)
        self.assertTrue(result.rolled_back)
        self.assertEqual(result.canary_replicas, 3)
        self.assertEqual(result.final_replicas, 2)
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)
        # Verify K8s API mutation reverted: 2 -> 3 (canary) -> 2 (rollback)
        self.assertEqual([rep for _, rep in k8s.mutation_log], [3, 2])
        self.assertIn("AUTO-ROLLBACK", result.detail)

    def test_single_replica_delta_observes_and_keeps_target_without_duplicate_patch(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        healthy_obs = TelemetrySnapshot(140.0, 0.002, 8.0, 0.42, 0.45, 0.0, 0.0, 0.0, 3)
        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=FakeTelemetryProvider([healthy_obs]),
            sleep_fn=lambda _s: None,
        )
        result = engine.execute(_make_plan(delta=1, threshold=0.05))
        self.assertEqual(result.outcome, IncidentOutcome.COMMITTED)
        self.assertEqual(result.final_replicas, 3)
        self.assertEqual([rep for _, rep in k8s.mutation_log], [3])

    def test_single_replica_delta_still_reverts_on_breach(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        bad_obs = TelemetrySnapshot(450.0, 0.09, 40.0, 0.80, 0.70, 1.0, 0.0, 0.0, 3)
        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=FakeTelemetryProvider([bad_obs]),
            sleep_fn=lambda _s: None,
        )
        result = engine.execute(_make_plan(delta=1, threshold=0.05))
        self.assertEqual(result.outcome, IncidentOutcome.ROLLED_BACK)
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)

    def test_latency_based_rollback_condition_supported(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=3)
        high_lat_obs = TelemetrySnapshot(360.0, 0.002, 20.0, 0.50, 0.50, 0.0, 0.0, 0.0, 4)
        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=FakeTelemetryProvider([high_lat_obs]),
            sleep_fn=lambda _s: None,
        )
        result = engine.execute(_make_plan(delta=2, metric="p95_latency_ms", threshold=250.0))
        self.assertTrue(result.rolled_back)
        self.assertEqual(result.final_replicas, 3)

    def test_scale_down_canary_commits_cleanly_when_healthy(self) -> None:
        k8s = FakeKubernetesScaleClient(initial_replicas=6)
        calm_obs = TelemetrySnapshot(70.0, 0.001, 4.0, 0.35, 0.42, 0.0, 0.0, 0.0, 5)
        engine = CanaryExecutionEngine(
            k8s_client=k8s,
            telemetry_provider=FakeTelemetryProvider([calm_obs]),
            sleep_fn=lambda _s: None,
        )
        result = engine.execute(_make_plan(delta=-2, threshold=0.05))
        self.assertEqual(result.outcome, IncidentOutcome.COMMITTED)
        self.assertEqual(result.canary_replicas, 5)
        self.assertEqual(result.final_replicas, 4)


if __name__ == "__main__":
    unittest.main()
