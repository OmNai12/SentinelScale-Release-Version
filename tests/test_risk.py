"""Unit tests for Module 2: Composite Risk Score Formulation (FR-2, Eq. 1 & 2)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.models import RiskBand, TelemetrySnapshot
from sentinelscale.risk.scorer import CompositeRiskScorer, clip_normalize


class TestCompositeRiskScorer(unittest.TestCase):
    def test_clip_normalize_below_min_returns_zero(self) -> None:
        self.assertEqual(clip_normalize(10.0, 50.0, 400.0), 0.0)

    def test_clip_normalize_above_max_returns_one(self) -> None:
        self.assertEqual(clip_normalize(900.0, 50.0, 400.0), 1.0)

    def test_clip_normalize_midpoint_returns_half(self) -> None:
        self.assertAlmostEqual(clip_normalize(225.0, 50.0, 400.0), 0.50, places=6)

    def test_clip_normalize_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            clip_normalize(100.0, 200.0, 200.0)

    def test_invalid_window_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CompositeRiskScorer(window_size=0)

    def test_all_minimum_signals_produce_zero_low_risk(self) -> None:
        scorer = CompositeRiskScorer(window_size=1)
        snap = TelemetrySnapshot(40.0, 0.0005, 1.0, 0.20, 0.30, 0.0, 0.0, 0.0)
        res = scorer.evaluate(snap)
        self.assertEqual(res.instantaneous_risk, 0.0)
        self.assertEqual(res.smoothed_risk, 0.0)
        self.assertEqual(res.band, RiskBand.LOW)
        self.assertFalse(res.should_trigger)

    def test_all_maximum_signals_produce_critical_one_risk(self) -> None:
        scorer = CompositeRiskScorer(window_size=1)
        snap = TelemetrySnapshot(500.0, 0.10, 80.0, 0.99, 0.99, 8.0, 3.0, 40.0)
        res = scorer.evaluate(snap)
        self.assertEqual(res.instantaneous_risk, 1.0)
        self.assertEqual(res.band, RiskBand.CRITICAL)
        self.assertTrue(res.should_trigger)
        self.assertEqual(len(res.elevated_signals), 8)

    def test_band_classification_boundaries_match_figure_2b(self) -> None:
        scorer = CompositeRiskScorer(window_size=1)
        self.assertEqual(scorer.classify_band(0.2999), RiskBand.LOW)
        self.assertEqual(scorer.classify_band(0.30), RiskBand.MEDIUM)
        self.assertEqual(scorer.classify_band(0.5999), RiskBand.MEDIUM)
        self.assertEqual(scorer.classify_band(0.60), RiskBand.HIGH)
        self.assertEqual(scorer.classify_band(0.80), RiskBand.HIGH)
        self.assertEqual(scorer.classify_band(0.8001), RiskBand.CRITICAL)

    def test_rolling_window_suppresses_single_tick_transient_noise(self) -> None:
        scorer = CompositeRiskScorer(window_size=3)
        quiet = TelemetrySnapshot(50.0, 0.001, 2.0, 0.35, 0.40, 0.0, 0.0, 0.0)
        brief_spike = TelemetrySnapshot(350.0, 0.025, 35.0, 0.65, 0.55, 0.0, 0.0, 5.0)
        scorer.evaluate(quiet)
        scorer.evaluate(quiet)
        third = scorer.evaluate(brief_spike)
        # Instantaneous R(t) > 0.40, but 3-tick rolling average stays < 0.30 -> no false alarm!
        self.assertGreater(third.instantaneous_risk, 0.40)
        self.assertLess(third.smoothed_risk, 0.30)
        self.assertEqual(third.band, RiskBand.LOW)
        self.assertFalse(third.should_trigger)

    def test_sustained_two_tick_spike_crosses_medium_trigger_threshold(self) -> None:
        scorer = CompositeRiskScorer(window_size=3)
        quiet = TelemetrySnapshot(68.0, 0.001, 4.0, 0.28, 0.42, 0.0, 0.0, 0.0)
        spike = TelemetrySnapshot(340.0, 0.024, 48.0, 0.68, 0.61, 0.0, 0.0, 6.0)
        r1 = scorer.evaluate(quiet)
        self.assertEqual(r1.band, RiskBand.LOW)
        scorer.evaluate(spike)
        r3 = scorer.evaluate(spike)
        self.assertGreaterEqual(r3.smoothed_risk, 0.30)
        self.assertIn(r3.band, (RiskBand.MEDIUM, RiskBand.HIGH))
        self.assertTrue(r3.should_trigger)

    def test_cpu_silent_node_degradation_triggers_risk_escalation(self) -> None:
        scorer = CompositeRiskScorer(window_size=1)
        # CPU is only 40% (below 70% HPA), but latency, 5xx, memory & Node NotReady spike
        s4_fault = TelemetrySnapshot(380.0, 0.035, 45.0, 0.40, 0.88, 1.0, 2.0, 0.0)
        res = scorer.evaluate(s4_fault)
        self.assertGreaterEqual(res.smoothed_risk, 0.55)
        self.assertTrue(res.should_trigger)

    def test_reset_clears_sliding_window_and_previous_band(self) -> None:
        scorer = CompositeRiskScorer(window_size=3)
        max_snap = TelemetrySnapshot(500.0, 0.10, 80.0, 0.99, 0.99, 8.0, 3.0, 40.0)
        scorer.evaluate(max_snap)
        scorer.reset()
        quiet = TelemetrySnapshot(50.0, 0.001, 2.0, 0.35, 0.40, 0.0, 0.0, 0.0)
        res = scorer.evaluate(quiet)
        self.assertEqual(res.previous_band, RiskBand.LOW)
        self.assertEqual(res.smoothed_risk, 0.0)


if __name__ == "__main__":
    unittest.main()
