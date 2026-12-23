"""Composite Risk Score Formulation (Section III-C, FR-2).

Implements Equations (1) and (2) from the SentinelScale IEEE Report:
  Eq. (1): s_tilde_i(t) = clip((s_i(t) - s_i^min) / (s_i^max - s_i^min), 0, 1)
  Eq. (2): R(t) = sum_{i=1}^8 w_i * s_tilde_i(t)
           R_bar(t) = (1 / W) * sum_{k=0}^{W-1} R(t - k)

Risk Bands (Figure 2b):
  - LOW      : R_bar(t) < 0.30
  - MEDIUM   : 0.30 <= R_bar(t) < 0.60
  - HIGH     : 0.60 <= R_bar(t) <= 0.80
  - CRITICAL : R_bar(t) > 0.80
"""

from __future__ import annotations

from collections import deque

from sentinelscale.models import RiskAssessment, RiskBand, TelemetrySnapshot
from sentinelscale.settings import (
    RiskBandConfig,
    SignalThresholdConfig,
    default_signal_configs,
)


def clip_normalize(value: float, min_threshold: float, max_threshold: float) -> float:
    """Normalize a raw signal s_i(t) into [0, 1] per Equation (1)."""
    if max_threshold <= min_threshold:
        raise ValueError("max_threshold must be strictly greater than min_threshold")
    scaled = (float(value) - min_threshold) / (max_threshold - min_threshold)
    if scaled <= 0.0:
        return 0.0
    if scaled >= 1.0:
        return 1.0
    return scaled


class CompositeRiskScorer:
    """Computes normalized signals, instantaneous R(t), rolling R_bar(t), and risk bands."""

    def __init__(
        self,
        signal_configs: dict[str, SignalThresholdConfig] | None = None,
        band_config: RiskBandConfig | None = None,
        window_size: int = 3,
        elevated_signal_threshold: float = 0.40,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size W must be >= 1")
        self.signal_configs = dict(signal_configs or default_signal_configs())
        total_weight = sum(cfg.weight for cfg in self.signal_configs.values())
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Signal weights must sum to 1.00; got {total_weight:.4f}")
        self.band_config = band_config or RiskBandConfig()
        self.window_size = window_size
        self.elevated_signal_threshold = elevated_signal_threshold
        self._history: deque[float] = deque(maxlen=window_size)
        self._previous_band: RiskBand = RiskBand.LOW

    def reset(self) -> None:
        """Clear sliding window history and reset previous band to LOW."""
        self._history.clear()
        self._previous_band = RiskBand.LOW

    def classify_band(self, risk_score: float) -> RiskBand:
        """Classify smoothed composite risk score R_bar(t) into Low/Medium/High/Critical."""
        if risk_score < self.band_config.medium_threshold:
            return RiskBand.LOW
        if risk_score < self.band_config.high_threshold:
            return RiskBand.MEDIUM
        if risk_score <= self.band_config.critical_threshold:
            return RiskBand.HIGH
        return RiskBand.CRITICAL

    def evaluate(self, snapshot: TelemetrySnapshot) -> RiskAssessment:
        """Evaluate an 8-signal snapshot and update rolling window state."""
        raw_signals = snapshot.signal_map()
        normalized: dict[str, float] = {}
        instantaneous = 0.0
        elevated: list[str] = []

        for name, cfg in self.signal_configs.items():
            raw_val = raw_signals[name]
            norm_val = clip_normalize(raw_val, cfg.min_threshold, cfg.max_threshold)
            normalized[name] = round(norm_val, 4)
            instantaneous += cfg.weight * norm_val
            if norm_val >= self.elevated_signal_threshold:
                elevated.append(name)

        instantaneous = min(1.0, max(0.0, instantaneous))
        self._history.append(instantaneous)
        smoothed = sum(self._history) / len(self._history)

        prev_band = self._previous_band
        current_band = self.classify_band(smoothed)
        self._previous_band = current_band

        # Proactive trigger gate: active whenever smoothed R_bar(t) >= 0.30 (Medium or higher).
        # Note: Cooldown & rate limits in Module 4 prevent repeated oscillatory actions.
        should_trigger = smoothed >= self.band_config.medium_threshold

        return RiskAssessment(
            normalized_signals=normalized,
            instantaneous_risk=round(instantaneous, 4),
            smoothed_risk=round(smoothed, 4),
            band=current_band,
            previous_band=prev_band,
            should_trigger=should_trigger,
            elevated_signals=elevated,
            timestamp=snapshot.timestamp,
        )
