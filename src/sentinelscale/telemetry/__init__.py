"""Module 1: Multi-Signal Telemetry Collector (FR-1)."""

from sentinelscale.telemetry.collector import (
    DEFAULT_PROMQL_TEMPLATES,
    FakeTelemetryProvider,
    PrometheusKubernetesCollector,
    TelemetryProvider,
    build_scenario_snapshots,
)

__all__ = [
    "DEFAULT_PROMQL_TEMPLATES",
    "FakeTelemetryProvider",
    "PrometheusKubernetesCollector",
    "TelemetryProvider",
    "build_scenario_snapshots",
]
