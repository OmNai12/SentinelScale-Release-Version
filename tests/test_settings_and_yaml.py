"""Unit tests for centralized settings (NFR-6) and strict YAML parser/serializer."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.settings import (
    RiskBandConfig,
    SignalThresholdConfig,
    default_signal_configs,
    load_settings,
)
from sentinelscale.yaml_compat import YAMLError, safe_dump_yaml, safe_load_yaml


class TestSettingsAndYAML(unittest.TestCase):
    def test_default_signal_weights_sum_to_one(self) -> None:
        signals = default_signal_configs()
        self.assertEqual(len(signals), 8)
        total = sum(cfg.weight for cfg in signals.values())
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_domain_weight_distribution_matches_table_2(self) -> None:
        signals = default_signal_configs()
        perf = sum(c.weight for c in signals.values() if c.category == "performance")
        health = sum(c.weight for c in signals.values() if c.category == "health")
        rel = sum(c.weight for c in signals.values() if c.category == "reliability")
        self.assertAlmostEqual(perf, 0.50, places=6)
        self.assertAlmostEqual(health, 0.30, places=6)
        self.assertAlmostEqual(rel, 0.20, places=6)

    def test_load_repo_sentinelscale_yaml(self) -> None:
        cfg_path = ROOT / "configs" / "sentinelscale.yaml"
        settings = load_settings(cfg_path)
        self.assertEqual(settings.controller.poll_interval_seconds, 15)
        self.assertEqual(settings.guardrails.max_actions_per_hour, 6)
        self.assertEqual(settings.guardrails.cooldown_seconds, 300)
        self.assertEqual(settings.qdrant.collection_name, "incident_memory")

    def test_invalid_weight_sum_raises_value_error(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        bad_signals = dict(settings.signals)
        bad_signals["p95_latency_ms"] = SignalThresholdConfig("performance", 0.55, 50.0, 400.0)
        broken = replace(settings, signals=bad_signals)
        with self.assertRaises(ValueError):
            broken.validate()

    def test_invalid_signal_threshold_bounds_rejected(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        bad_signals = dict(settings.signals)
        bad_signals["queue_depth"] = SignalThresholdConfig("performance", 0.10, 100.0, 20.0)
        broken = replace(settings, signals=bad_signals)
        with self.assertRaises(ValueError):
            broken.validate()

    def test_invalid_risk_band_ordering_rejected(self) -> None:
        settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
        broken = replace(settings, risk_bands=RiskBandConfig(0.65, 0.50, 0.80))
        with self.assertRaises(ValueError):
            broken.validate()

    def test_env_overrides_apply_cleanly(self) -> None:
        old = os.environ.get("SENTINELSCALE_QDRANT_URL")
        os.environ["SENTINELSCALE_QDRANT_URL"] = "http://qdrant.local:6333"
        try:
            settings = load_settings(ROOT / "configs" / "sentinelscale.yaml")
            self.assertEqual(settings.qdrant.url, "http://qdrant.local:6333")
        finally:
            if old is None:
                os.environ.pop("SENTINELSCALE_QDRANT_URL", None)
            else:
                os.environ["SENTINELSCALE_QDRANT_URL"] = old

    def test_missing_explicit_config_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_settings(Path(tmp) / "does_not_exist.yaml")

    def test_yaml_round_trip_nested_mapping_and_inline_dict(self) -> None:
        sample = {
            "action_plan": {
                "action_type": "scale",
                "target": {"kind": "Deployment", "name": "demo-service", "namespace": "default"},
                "parameters": {"replicas_delta": 2, "max_surge": "25%"},
            }
        }
        dumped = safe_dump_yaml(sample)
        reloaded = safe_load_yaml(dumped)
        self.assertEqual(reloaded, sample)

    def test_malformed_yaml_raises_yaml_error(self) -> None:
        with self.assertRaises(YAMLError):
            safe_load_yaml("action_plan:\n  target: { unclosed_brace: 123")


if __name__ == "__main__":
    unittest.main()
