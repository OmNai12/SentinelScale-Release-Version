"""Canary Execution & Automatic Rollback Engine (FR-7, Threat T4).

Applies 50% of the requested `replicas_delta` incrementally via the Kubernetes AppsV1 API,
observes the plan's `rollback_condition` over the observation window, and either commits
the remaining delta or reverts automatically to the pre-action replica count on breach.
"""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Protocol

from sentinelscale.models import (
    ActionPlan,
    CanaryExecutionResult,
    IncidentOutcome,
    TargetResource,
    TelemetrySnapshot,
)
from sentinelscale.settings import CanaryConfig, KubernetesConnectionConfig
from sentinelscale.telemetry.collector import TelemetryProvider


def compute_canary_step(replicas_delta: int, canary_fraction: float = 0.50) -> int:
    """Compute signed incremental canary step (default 50% of `replicas_delta`)."""
    if replicas_delta == 0:
        return 0
    magnitude = max(1, math.ceil(abs(replicas_delta) * canary_fraction))
    magnitude = min(magnitude, abs(replicas_delta))
    return magnitude if replicas_delta > 0 else -magnitude


class KubernetesScaleClient(Protocol):
    """Protocol for reading and mutating Kubernetes Deployment/StatefulSet replicas."""

    def get_replicas(self, target: TargetResource) -> int: ...

    def set_replicas(self, target: TargetResource, replicas: int) -> None: ...


class LiveKubernetesScaleClient:
    """Kubernetes AppsV1 API client scaling Deployments and StatefulSets in Minikube/GKE.

    ==========================================================================
    [PLUG-IN POINT 1] Connecting Your Local Minikube Cluster
    --------------------------------------------------------------------------
    1. Start Minikube and deploy the demo workload:
         `minikube start`
         `kubectl apply -f deploy/kubernetes/`
    2. Set `SENTINELSCALE_K8S_MODE=live` and `SENTINELSCALE_K8S_CONTEXT=minikube`
       in `.env` (or `configs/sentinelscale.yaml`).
    ==========================================================================
    """

    def __init__(self, config: KubernetesConnectionConfig) -> None:
        self.config = config
        self._apps_v1 = None

    def _ensure_api(self) -> None:
        if self._apps_v1 is not None:
            return
        from kubernetes import client, config as k8s_config  # type: ignore[import-untyped]

        if self.config.in_cluster:
            k8s_config.load_incluster_config()
        else:
            kubeconfig = os.path.expanduser(self.config.kubeconfig_path)
            k8s_config.load_kube_config(
                config_file=kubeconfig,
                context=self.config.context or None,
            )
        self._apps_v1 = client.AppsV1Api()

    def get_replicas(self, target: TargetResource) -> int:
        self._ensure_api()
        assert self._apps_v1 is not None
        if target.kind == "StatefulSet":
            scale = self._apps_v1.read_namespaced_stateful_set_scale(
                name=target.name, namespace=target.namespace
            )
        else:
            scale = self._apps_v1.read_namespaced_deployment_scale(
                name=target.name, namespace=target.namespace
            )
        return int(scale.spec.replicas or 1)

    def set_replicas(self, target: TargetResource, replicas: int) -> None:
        self._ensure_api()
        assert self._apps_v1 is not None
        body = {"spec": {"replicas": int(replicas)}}
        if target.kind == "StatefulSet":
            self._apps_v1.patch_namespaced_stateful_set_scale(
                name=target.name, namespace=target.namespace, body=body
            )
        else:
            self._apps_v1.patch_namespaced_deployment_scale(
                name=target.name, namespace=target.namespace, body=body
            )


class FakeKubernetesScaleClient:
    """In-memory Kubernetes scale stub recording every replica mutation for tests (NFR-5)."""

    def __init__(self, initial_replicas: int = 2) -> None:
        self._default_replicas = initial_replicas
        self._replicas: dict[str, int] = {}
        self.mutation_log: list[tuple[str, int]] = []

    def get_replicas(self, target: TargetResource) -> int:
        return self._replicas.get(target.key(), self._default_replicas)

    def set_replicas(self, target: TargetResource, replicas: int) -> None:
        self._replicas[target.key()] = int(replicas)
        self.mutation_log.append((target.key(), int(replicas)))


class CanaryExecutionEngine:
    """Executes Steps 9-12: 50% canary scale, metric observation, commit or auto-rollback."""

    def __init__(
        self,
        k8s_client: KubernetesScaleClient,
        telemetry_provider: TelemetryProvider,
        config: CanaryConfig | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.k8s_client = k8s_client
        self.telemetry_provider = telemetry_provider
        self.config = config or CanaryConfig()
        self._sleep = sleep_fn or time.sleep

    def execute(self, plan: ActionPlan) -> CanaryExecutionResult:
        """Apply canary step, observe rollback_condition, and commit or revert."""
        t0 = time.perf_counter()
        target = plan.target
        initial_replicas = self.k8s_client.get_replicas(target)
        total_delta = plan.parameters.replicas_delta
        canary_delta = compute_canary_step(total_delta, self.config.canary_fraction)
        canary_replicas = initial_replicas + canary_delta

        # Step 9: Apply 50% canary step
        self.k8s_client.set_replicas(target, canary_replicas)

        # Step 10: Wait observation window and scrape health telemetry
        if self.config.observation_window_seconds > 0:
            self._sleep(self.config.observation_window_seconds)

        observed_snapshot: TelemetrySnapshot = self.telemetry_provider.collect(target)
        metric_name = plan.rollback_condition.metric
        threshold = plan.rollback_condition.threshold
        observed_val = observed_snapshot.get_metric(metric_name)

        # Step 11: Evaluate rollback_condition breach
        if observed_val > threshold:
            # Step 11b: Automatic rollback to pre-action replica count (Threat T4 mitigation)
            self.k8s_client.set_replicas(target, initial_replicas)
            elapsed = max(round(time.perf_counter() - t0, 2), self.config.observation_window_seconds)
            detail = (
                f"Canary {canary_delta:+d} replica -> BREACH ({metric_name}={observed_val:.4f} > "
                f"{threshold:.4f}) -> AUTO-ROLLBACK to {initial_replicas} replicas"
            )
            return CanaryExecutionResult(
                outcome=IncidentOutcome.ROLLED_BACK,
                initial_replicas=initial_replicas,
                canary_replicas=canary_replicas,
                final_replicas=initial_replicas,
                canary_delta=canary_delta,
                total_requested_delta=total_delta,
                observed_metric_name=metric_name,
                observed_metric_value=observed_val,
                rollback_threshold=threshold,
                rolled_back=True,
                mttr_seconds=elapsed,
                detail=detail,
                post_snapshot=observed_snapshot,
            )

        # Step 12: Healthy canary -> commit remaining delta if any
        final_replicas = initial_replicas + total_delta
        if final_replicas != canary_replicas:
            self.k8s_client.set_replicas(target, final_replicas)

        elapsed = max(round(time.perf_counter() - t0, 2), self.config.observation_window_seconds)
        detail = (
            f"{canary_delta:+d} replica -> observe p95={observed_snapshot.p95_latency_ms:.0f}ms, "
            f"err={observed_snapshot.error_rate_5xx * 100:.1f}% -> COMMIT ({total_delta:+d})"
        )
        return CanaryExecutionResult(
            outcome=IncidentOutcome.COMMITTED,
            initial_replicas=initial_replicas,
            canary_replicas=canary_replicas,
            final_replicas=final_replicas,
            canary_delta=canary_delta,
            total_requested_delta=total_delta,
            observed_metric_name=metric_name,
            observed_metric_value=observed_val,
            rollback_threshold=threshold,
            rolled_back=False,
            mttr_seconds=elapsed,
            detail=detail,
            post_snapshot=observed_snapshot,
        )
