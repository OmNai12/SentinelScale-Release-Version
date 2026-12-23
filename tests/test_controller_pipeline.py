"""End-to-end tests for the 12-Step Controller Pipeline, CLI commands, and S1-S5 Simulator."""

from __future__ import annotations

from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinelscale.controller.cli import main as cli_main
from sentinelscale.controller.pipeline import (
    SentinelScaleController,
    build_controller_from_settings,
)
from sentinelscale.execution.canary import CanaryExecutionEngine, FakeKubernetesScaleClient
from sentinelscale.feedback.store import InMemoryIncidentStore
from sentinelscale.guardrails.validator import GuardrailValidator
from sentinelscale.models import IncidentOutcome, TargetResource, TelemetrySnapshot
from sentinelscale.planner.agent import AgenticPlanner
from sentinelscale.risk.scorer import CompositeRiskScorer
from sentinelscale.settings import load_settings
from sentinelscale.telemetry.collector import FakeTelemetryProvider, build_scenario_snapshots
from simulations.run_simulation import run_all_benchmarks, simulate_run


class TestControllerPipelineAndCLI(unittest.TestCase):
    def test_low_risk_tick_takes_no_action(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        quiet = TelemetrySnapshot(62.0, 0.001, 3.0, 0.25, 0.40, 0.0, 0.0, 0.0, 2)
        ctrl = build_controller_from_settings(
            settings=settings,
            telemetry_override=FakeTelemetryProvider([quiet], replica_reader=k8s.get_replicas),
            k8s_override=k8s,
            fast_simulation_sleep=True,
        )
        report = ctrl.run_single_tick()
        self.assertFalse(report.triggered)
        self.assertIsNone(report.execution_result)
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)

    def test_full_s1_load_spike_closed_loop_scales_and_persists_outcome(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        snaps = build_scenario_snapshots("S1")
        ctrl = build_controller_from_settings(
            settings=settings,
            telemetry_override=FakeTelemetryProvider(snaps, replica_reader=k8s.get_replicas),
            k8s_override=k8s,
            seed_memory=True,
            fast_simulation_sleep=True,
        )
        reports = ctrl.run_loop(max_ticks=4, sleep_between_ticks=False, log_callback=None)
        triggered_reports = [r for r in reports if r.execution_result is not None]
        self.assertEqual(len(triggered_reports), 1)
        self.assertEqual(triggered_reports[0].execution_result.outcome, IncidentOutcome.COMMITTED)
        self.assertEqual(k8s.get_replicas(TargetResource()), 4)
        # 2 seeded + 1 newly committed S1 outcome = 3 records in incident_memory
        self.assertGreaterEqual(ctrl.incident_store.count(), 3)

    def test_malformed_llm_yaml_blocked_by_t3_and_logged_to_rag(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        spike = TelemetrySnapshot(390.0, 0.04, 52.0, 0.85, 0.80, 2.0, 0.0, 15.0, 2)
        telemetry = FakeTelemetryProvider([spike])
        store = InMemoryIncidentStore()
        bad_planner = AgenticPlanner(llm_callable=lambda _p: "action_plan:\n  action_type: invalid_verb")

        ctrl = SentinelScaleController(
            settings=settings,
            telemetry=telemetry,
            risk_scorer=CompositeRiskScorer(window_size=1),
            planner=bad_planner,
            guardrails=GuardrailValidator(),
            k8s_client=k8s,
            execution_engine=CanaryExecutionEngine(k8s, telemetry, sleep_fn=lambda _s: None),
            incident_store=store,
        )
        report = ctrl.run_single_tick()
        self.assertTrue(report.triggered)
        assert report.guardrail_decision is not None
        self.assertFalse(report.guardrail_decision.approved)
        self.assertEqual(report.guardrail_decision.threat_category, "T3")
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)
        self.assertEqual(store.count(), 1)
        assert report.memory_record is not None
        self.assertEqual(report.memory_record.outcome, IncidentOutcome.REJECTED_BY_GUARDRAIL)

    def test_pipeline_canary_rollback_logs_rolled_back_outcome_to_rag(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        trigger_snap = TelemetrySnapshot(380.0, 0.03, 50.0, 0.82, 0.78, 1.0, 0.0, 10.0, 2)
        breach_canary_obs = TelemetrySnapshot(420.0, 0.14, 58.0, 0.88, 0.82, 3.0, 0.0, 12.0, 3)
        telemetry = FakeTelemetryProvider([trigger_snap, breach_canary_obs])
        store = InMemoryIncidentStore()

        ctrl = SentinelScaleController(
            settings=settings,
            telemetry=telemetry,
            risk_scorer=CompositeRiskScorer(window_size=1),
            planner=AgenticPlanner(replace(settings.planner, mode="rule_only")),
            guardrails=GuardrailValidator(),
            k8s_client=k8s,
            execution_engine=CanaryExecutionEngine(k8s, telemetry, sleep_fn=lambda _s: None),
            incident_store=store,
        )
        report = ctrl.run_single_tick()
        assert report.execution_result is not None
        self.assertEqual(report.execution_result.outcome, IncidentOutcome.ROLLED_BACK)
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)
        assert report.memory_record is not None
        self.assertEqual(report.memory_record.outcome, IncidentOutcome.ROLLED_BACK)

    def test_hitl_critical_gate_defers_execution_until_operator_approves(self) -> None:
        base_settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        hitl_ctrl_cfg = replace(base_settings.controller, hitl_require_approval_on_critical=True)
        settings = replace(base_settings, controller=hitl_ctrl_cfg)

        k8s = FakeKubernetesScaleClient(initial_replicas=2)
        crit_snap = TelemetrySnapshot(500.0, 0.09, 75.0, 0.96, 0.95, 6.0, 2.0, 30.0, 2)
        telemetry = FakeTelemetryProvider([crit_snap])

        ctrl = SentinelScaleController(
            settings=settings,
            telemetry=telemetry,
            risk_scorer=CompositeRiskScorer(window_size=1),
            planner=AgenticPlanner(replace(settings.planner, mode="rule_only")),
            guardrails=GuardrailValidator(),
            k8s_client=k8s,
            execution_engine=CanaryExecutionEngine(k8s, telemetry, sleep_fn=lambda _s: None),
            incident_store=InMemoryIncidentStore(),
            hitl_approver=lambda _plan, _risk: False,
        )
        report = ctrl.run_single_tick()
        self.assertTrue(report.hitl_deferred)
        self.assertIsNone(report.execution_result)
        self.assertEqual(k8s.get_replicas(TargetResource()), 2)

    def test_cli_simulate_s1_outputs_audited_trace(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["--config", str(ROOT / "configs" / "sentinelscale.yaml"), "simulate", "--scenario", "S1"]
            )
        output = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Telemetry:", output)
        self.assertIn("Guardrails: PASS", output)
        self.assertIn("Canary:", output)
        self.assertIn("COMMIT", output)

    def test_cli_run_mock_mode_with_bounded_ticks_and_no_sleep(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--config",
                    str(ROOT / "configs" / "sentinelscale.yaml"),
                    "run",
                    "--namespace",
                    "default",
                    "--interval",
                    "15s",
                    "--ticks",
                    "3",
                    "--no-sleep",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("SentinelScale Controller active", buf.getvalue())

    def test_cli_check_connections_succeeds(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["--config", str(ROOT / "configs" / "sentinelscale.yaml"), "check-connections"]
            )
        self.assertEqual(rc, 0)
        self.assertIn("SentinelScale Integration Readiness Check", buf.getvalue())

    def test_simulation_sentinelscale_outperforms_default_hpa_on_cpu_silent_s4(self) -> None:
        hpa_s4 = simulate_run("S4", "default_hpa")
        ss_s4 = simulate_run("S4", "sentinelscale")
        self.assertLess(ss_s4.slo_violation_rate_pct, hpa_s4.slo_violation_rate_pct)
        self.assertLess(ss_s4.mttr_seconds, hpa_s4.mttr_seconds)

    def test_run_all_benchmarks_exports_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            results = run_all_benchmarks(output_dir=out_dir)
            self.assertEqual(len(results), 15)  # 5 scenarios * 3 controllers
            self.assertTrue((out_dir / "s1_s5_benchmark_results.json").exists())
            self.assertTrue((out_dir / "s1_s5_benchmark_results.csv").exists())


if __name__ == "__main__":
    unittest.main()
