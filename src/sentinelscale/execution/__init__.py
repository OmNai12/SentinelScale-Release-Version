"""Module 5: Canary Execution & Automatic Rollback Engine (FR-7, Threat T4)."""

from sentinelscale.execution.canary import (
    CanaryExecutionEngine,
    FakeKubernetesScaleClient,
    KubernetesScaleClient,
    LiveKubernetesScaleClient,
    compute_canary_step,
)

__all__ = [
    "CanaryExecutionEngine",
    "FakeKubernetesScaleClient",
    "KubernetesScaleClient",
    "LiveKubernetesScaleClient",
    "compute_canary_step",
]
