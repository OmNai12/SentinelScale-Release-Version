"""Unit tests for Module 1: Multi-Signal Telemetry Collector (FR-1)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.models import SIGNAL_NAMES, TargetResource, TelemetrySnapshot
from sentinelscale.settings import KubernetesConnectionConfig, PrometheusConnectionConfig
from sentinelscale.telemetry.collector import (
    DEFAULT_PROMQL_TEMPLATES,
    FakeTelemetryProvider,
    PrometheusKubernetesCollector,
    build_scenario_snapshots,
)


class TestTelemetryCollector(unittest.TestCase):
    def test_default_promql_covers_all_eight_signals(self) -> None:
        self.assertEqual(set(DEFAULT_PROMQL_TEMPLATES.keys()), set(SIGNAL_NAMES))

    def test_fake_telemetry_provider_default_baseline(self) -> None:
        provider = FakeTelemetryProvider()
        snap = provider.collect(TargetResource("Deployment", "demo-service", "default"))
        self.assertEqual(len(snap.signal_map()), 8)
        self.assertLess(snap.p95_latency_ms, 100.0)
        self.assertEqual(snap.current_replicas, 2)

    def test_fake_telemetry_provider_fifo_queue_and_hold_last(self) -> None:
        s1 = TelemetrySnapshot(100.0, 0.002, 5.0, 0.30, 0.40, 0.0, 0.0, 0.0, 2)
        s2 = TelemetrySnapshot(320.0, 0.025, 45.0, 0.72, 0.65, 1.0, 0.0, 5.0, 3)
        provider = FakeTelemetryProvider([s1, s2])
        self.assertEqual(provider.collect().p95_latency_ms, 100.0)
        self.assertEqual(provider.collect().p95_latency_ms, 320.0)
        # Subsequent call holds last snapshot cleanly
        self.assertEqual(provider.collect().p95_latency_ms, 320.0)

    def test_fake_telemetry_replica_reader_syncs_live_replicas(self) -> None:
        replicas = {"count": 2}
        provider = FakeTelemetryProvider(replica_reader=lambda _tgt: replicas["count"])
        self.assertEqual(provider.collect().current_replicas, 2)
        replicas["count"] = 4
        self.assertEqual(provider.collect().current_replicas, 4)

    def test_prometheus_collector_parses_mock_http_responses(self) -> None:
        def fake_http(url: str, _timeout: float) -> dict:
            if "histogram_quantile" in url:
                val = "285.5"
            elif "5.." in url:
                val = "0.021"
            elif "queue_depth" in url:
                val = "36"
            else:
                val = "0.45"
            return {"status": "success", "data": {"result": [{"value": [1700000000, val]}]}}

        collector = PrometheusKubernetesCollector(
            prometheus_config=PrometheusConnectionConfig(mode="live", url="http://prom:9090"),
            kubernetes_config=KubernetesConnectionConfig(mode="mock"),
            http_get_json=fake_http,
        )
        snap = collector.collect(TargetResource("Deployment", "demo-service", "default"))
        self.assertAlmostEqual(snap.p95_latency_ms, 285.5)
        self.assertAlmostEqual(snap.error_rate_5xx, 0.021)
        self.assertAlmostEqual(snap.queue_depth, 36.0)

    def test_prometheus_collector_handles_empty_series_and_nan(self) -> None:
        calls = {"idx": 0}

        def fake_http(_url: str, _timeout: float) -> dict:
            calls["idx"] += 1
            if calls["idx"] % 2 == 0:
                return {"status": "success", "data": {"result": []}}
            return {"status": "success", "data": {"result": [{"value": [1700000000, "NaN"]}]}}

        collector = PrometheusKubernetesCollector(
            prometheus_config=PrometheusConnectionConfig(mode="live"),
            kubernetes_config=KubernetesConnectionConfig(mode="mock"),
            http_get_json=fake_http,
        )
        snap = collector.collect()
        for val in snap.signal_map().values():
            self.assertEqual(val, 0.0)

    def test_prometheus_collector_raises_on_error_status(self) -> None:
        collector = PrometheusKubernetesCollector(
            prometheus_config=PrometheusConnectionConfig(mode="live"),
            kubernetes_config=KubernetesConnectionConfig(mode="mock"),
            http_get_json=lambda _u, _t: {"status": "error", "error": "bad PromQL"},
        )
        with self.assertRaises(RuntimeError):
            collector.collect()

    def test_telemetry_metric_aliases_resolve_correctly(self) -> None:
        snap = TelemetrySnapshot(250.0, 0.015, 22.0, 0.60, 0.55, 2.0, 1.0, 8.0)
        self.assertEqual(snap.get_metric("error_rate"), 0.015)
        self.assertEqual(snap.get_metric("p95_latency"), 250.0)
        self.assertEqual(snap.get_metric("restarts"), 2.0)
        with self.assertRaises(KeyError):
            snap.get_metric("nonexistent_metric")

    def test_scenario_builders_cover_s1_through_s5(self) -> None:
        for sc in ("S1", "S2", "S3", "S4", "S5"):
            snaps = build_scenario_snapshots(sc)
            self.assertEqual(len(snaps), 5)

    def test_push_appends_new_snapshot_dynamically(self) -> None:
        provider = FakeTelemetryProvider()
        provider.push(TelemetrySnapshot(399.0, 0.04, 50.0, 0.80, 0.70, 0.0, 0.0, 10.0))
        self.assertEqual(provider.collect().p95_latency_ms, 399.0)


if __name__ == "__main__":
    unittest.main()
