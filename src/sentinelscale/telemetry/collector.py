"""Multi-Signal Telemetry Collector (FR-1).

Polls Prometheus, cAdvisor, kube-state-metrics, and the Kubernetes API every 15 seconds
to collect all eight operational signals across Performance, Health, and Reliability:
1. p95_latency_ms        (Performance)
2. error_rate_5xx        (Performance)
3. queue_depth           (Performance)
4. cpu_utilization       (Health)
5. memory_utilization    (Health)
6. pod_restart_count     (Reliability)
7. node_not_ready_events (Reliability)
8. throttling_events     (Health)
"""

from __future__ import annotations

from collections import deque
import json
import os
from typing import Callable, Iterable, Protocol
import urllib.parse
import urllib.request

from sentinelscale.models import TargetResource, TelemetrySnapshot
from sentinelscale.settings import KubernetesConnectionConfig, PrometheusConnectionConfig


# ==============================================================================
# [PLUG-IN POINT 2] Production PromQL Templates for Minikube / GKE Prometheus
# Customize label selectors here if your cluster uses custom service labels.
# ==============================================================================
DEFAULT_PROMQL_TEMPLATES: dict[str, str] = {
    "p95_latency_ms": (
        '1000 * histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket'
        '{{namespace="{namespace}", app="{name}"}}[1m])) by (le))'
    ),
    "error_rate_5xx": (
        'sum(rate(http_requests_total{{namespace="{namespace}", app="{name}", status=~"5.."}}[1m])) '
        '/ clamp_min(sum(rate(http_requests_total{{namespace="{namespace}", app="{name}"}}[1m])), 0.001)'
    ),
    "queue_depth": (
        'avg(app_request_queue_depth{{namespace="{namespace}", app="{name}"}})'
    ),
    "cpu_utilization": (
        'sum(rate(container_cpu_usage_seconds_total{{namespace="{namespace}", pod=~"{name}-.*"}}[1m])) '
        '/ clamp_min(sum(kube_pod_container_resource_limits{{namespace="{namespace}", pod=~"{name}-.*", resource="cpu"}}), 0.001)'
    ),
    "memory_utilization": (
        'sum(container_memory_working_set_bytes{{namespace="{namespace}", pod=~"{name}-.*"}}) '
        '/ clamp_min(sum(kube_pod_container_resource_limits{{namespace="{namespace}", pod=~"{name}-.*", resource="memory"}}), 1)'
    ),
    "pod_restart_count": (
        'sum(increase(kube_pod_container_status_restarts_total{{namespace="{namespace}", pod=~"{name}-.*"}}[5m]))'
    ),
    "node_not_ready_events": (
        'sum(kube_node_status_condition{{condition="Ready", status!="true"}})'
    ),
    "throttling_events": (
        'sum(increase(container_cpu_cfs_throttled_periods_total{{namespace="{namespace}", pod=~"{name}-.*"}}[1m]))'
    ),
}


class TelemetryProvider(Protocol):
    """Protocol implemented by both live Prometheus/K8s collectors and unit-test fakes."""

    def collect(self, target: TargetResource | None = None) -> TelemetrySnapshot:
        """Collect an 8-signal operational telemetry snapshot."""


class PrometheusKubernetesCollector:
    """Live telemetry collector scraping Prometheus HTTP API + Kubernetes AppsV1/CoreV1 API.

    When you start your local Minikube cluster and port-forward Prometheus:
      1. `minikube start`
      2. `kubectl port-forward -n monitoring svc/prometheus-server 9090:80`
      3. Set `SENTINELSCALE_TELEMETRY_MODE=live` and `SENTINELSCALE_K8S_MODE=live` in `.env`
    """

    def __init__(
        self,
        prometheus_config: PrometheusConnectionConfig,
        kubernetes_config: KubernetesConnectionConfig,
        promql_templates: dict[str, str] | None = None,
        http_get_json: Callable[[str, float], dict] | None = None,
    ) -> None:
        self.prometheus_config = prometheus_config
        self.kubernetes_config = kubernetes_config
        self.promql_templates = dict(promql_templates or DEFAULT_PROMQL_TEMPLATES)
        self._http_get_json = http_get_json or self._default_http_get_json
        self._apps_v1 = None
        self._core_v1 = None

    @staticmethod
    def _default_http_get_json(url: str, timeout: float) -> dict:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _ensure_k8s_clients(self) -> None:
        if self._apps_v1 is not None or self.kubernetes_config.mode != "live":
            return
        from kubernetes import client, config  # type: ignore[import-untyped]

        if self.kubernetes_config.in_cluster:
            config.load_incluster_config()
        else:
            kubeconfig = os.path.expanduser(self.kubernetes_config.kubeconfig_path)
            config.load_kube_config(
                config_file=kubeconfig,
                context=self.kubernetes_config.context or None,
            )
        self._apps_v1 = client.AppsV1Api()
        self._core_v1 = client.CoreV1Api()

    def query_prometheus_scalar(self, promql: str) -> float:
        """Execute an instant PromQL query against `/api/v1/query` and return scalar value."""
        base = self.prometheus_config.url.rstrip("/")
        encoded = urllib.parse.urlencode({"query": promql})
        url = f"{base}/api/v1/query?{encoded}"
        payload = self._http_get_json(url, self.prometheus_config.timeout_seconds)
        if payload.get("status") != "success":
            raise RuntimeError(f"Prometheus query failed: {payload}")
        results = payload.get("data", {}).get("result", [])
        if not results:
            return 0.0
        value_pair = results[0].get("value", [0, "0"])
        raw_val = float(value_pair[1])
        if raw_val != raw_val:  # NaN guard
            return 0.0
        return raw_val

    def _read_current_replicas(self, target: TargetResource) -> int:
        if self.kubernetes_config.mode != "live":
            return 2
        self._ensure_k8s_clients()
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

    def collect(self, target: TargetResource | None = None) -> TelemetrySnapshot:
        active_target = target or TargetResource()
        values: dict[str, float] = {}
        for signal_name, template in self.promql_templates.items():
            promql = template.format(
                namespace=active_target.namespace,
                name=active_target.name,
            )
            values[signal_name] = max(0.0, self.query_prometheus_scalar(promql))

        replicas = self._read_current_replicas(active_target)
        return TelemetrySnapshot(
            p95_latency_ms=values["p95_latency_ms"],
            error_rate_5xx=values["error_rate_5xx"],
            queue_depth=values["queue_depth"],
            cpu_utilization=values["cpu_utilization"],
            memory_utilization=values["memory_utilization"],
            pod_restart_count=values["pod_restart_count"],
            node_not_ready_events=values["node_not_ready_events"],
            throttling_events=values["throttling_events"],
            current_replicas=replicas,
            target=active_target,
        )


class FakeTelemetryProvider:
    """Deterministic telemetry provider for offline unit tests and local dry-run simulation (NFR-5)."""

    def __init__(
        self,
        snapshots: Iterable[TelemetrySnapshot] | None = None,
        replica_reader: Callable[[TargetResource], int] | None = None,
    ) -> None:
        self._queue: deque[TelemetrySnapshot] = deque(snapshots or [])
        self._last: TelemetrySnapshot | None = None
        self._replica_reader = replica_reader

    def push(self, snapshot: TelemetrySnapshot) -> None:
        self._queue.append(snapshot)

    def collect(self, target: TargetResource | None = None) -> TelemetrySnapshot:
        active_target = target or TargetResource()
        if self._queue:
            snap = self._queue.popleft()
            self._last = snap
        elif self._last is not None:
            snap = self._last
        else:
            snap = TelemetrySnapshot(
                p95_latency_ms=68.0,
                error_rate_5xx=0.001,
                queue_depth=4.0,
                cpu_utilization=0.28,
                memory_utilization=0.42,
                pod_restart_count=0.0,
                node_not_ready_events=0.0,
                throttling_events=0.0,
                current_replicas=2,
                target=active_target,
            )

        if self._replica_reader is not None:
            current_rep = self._replica_reader(active_target)
            return TelemetrySnapshot(
                p95_latency_ms=snap.p95_latency_ms,
                error_rate_5xx=snap.error_rate_5xx,
                queue_depth=snap.queue_depth,
                cpu_utilization=snap.cpu_utilization,
                memory_utilization=snap.memory_utilization,
                pod_restart_count=snap.pod_restart_count,
                node_not_ready_events=snap.node_not_ready_events,
                throttling_events=snap.throttling_events,
                current_replicas=current_rep,
                timestamp=snap.timestamp,
                target=active_target,
            )
        return snap


def build_scenario_snapshots(
    scenario: str = "S1", target: TargetResource | None = None
) -> list[TelemetrySnapshot]:
    """Build representative multi-tick telemetry traces for Scenarios S1-S5 (Section V-B/C)."""
    tgt = target or TargetResource()
    key = scenario.upper()

    if key == "S1":
        # Listing 2: S1 3x Load-Spike trace (steady -> sudden 3x latency/queue surge -> canary -> recovery)
        return [
            TelemetrySnapshot(68.0, 0.001, 4.0, 0.28, 0.42, 0.0, 0.0, 0.0, 2, target=tgt),
            TelemetrySnapshot(310.0, 0.018, 42.0, 0.64, 0.58, 0.0, 0.0, 4.0, 2, target=tgt),
            TelemetrySnapshot(340.0, 0.024, 48.0, 0.68, 0.61, 0.0, 0.0, 6.0, 2, target=tgt),
            # Canary observation tick (healthy improvement after +1 canary pod)
            TelemetrySnapshot(174.0, 0.005, 16.0, 0.51, 0.52, 0.0, 0.0, 1.0, 3, target=tgt),
            # Post-commit steady recovery
            TelemetrySnapshot(112.0, 0.002, 7.0, 0.41, 0.46, 0.0, 0.0, 0.0, 4, target=tgt),
        ]
    if key == "S3":
        # S3: Noisy Neighbor (CPU throttling + latency spike)
        return [
            TelemetrySnapshot(75.0, 0.001, 5.0, 0.36, 0.44, 0.0, 0.0, 1.0, 2, target=tgt),
            TelemetrySnapshot(295.0, 0.015, 35.0, 0.86, 0.62, 0.0, 0.0, 22.0, 2, target=tgt),
            TelemetrySnapshot(320.0, 0.019, 39.0, 0.88, 0.64, 0.0, 0.0, 24.0, 2, target=tgt),
            TelemetrySnapshot(160.0, 0.004, 14.0, 0.55, 0.50, 0.0, 0.0, 4.0, 3, target=tgt),
            TelemetrySnapshot(105.0, 0.001, 6.0, 0.44, 0.47, 0.0, 0.0, 1.0, 4, target=tgt),
        ]
    if key == "S4":
        # S4: Node Degradation (CPU stays low < 50%, so Default HPA fails; Node NotReady + memory + latency rise)
        return [
            TelemetrySnapshot(80.0, 0.001, 6.0, 0.32, 0.48, 0.0, 0.0, 0.0, 2, target=tgt),
            TelemetrySnapshot(365.0, 0.028, 44.0, 0.42, 0.86, 1.0, 1.0, 2.0, 2, target=tgt),
            TelemetrySnapshot(390.0, 0.033, 50.0, 0.44, 0.88, 1.0, 2.0, 3.0, 2, target=tgt),
            TelemetrySnapshot(180.0, 0.006, 15.0, 0.38, 0.62, 0.0, 0.0, 0.0, 3, target=tgt),
            TelemetrySnapshot(118.0, 0.002, 8.0, 0.34, 0.52, 0.0, 0.0, 0.0, 4, target=tgt),
        ]
    if key == "S5":
        # S5: Pod Crash Loops (CPU silent, high restarts + 5xx errors; includes rollback test option)
        return [
            TelemetrySnapshot(82.0, 0.002, 5.0, 0.30, 0.45, 0.0, 0.0, 0.0, 2, target=tgt),
            TelemetrySnapshot(350.0, 0.042, 40.0, 0.38, 0.65, 4.0, 0.0, 0.0, 2, target=tgt),
            TelemetrySnapshot(380.0, 0.048, 46.0, 0.40, 0.68, 5.0, 0.0, 0.0, 2, target=tgt),
            TelemetrySnapshot(190.0, 0.009, 18.0, 0.35, 0.55, 1.0, 0.0, 0.0, 3, target=tgt),
            TelemetrySnapshot(125.0, 0.003, 9.0, 0.31, 0.49, 0.0, 0.0, 0.0, 4, target=tgt),
        ]

    # S2: Diurnal wave peak crossing
    return [
        TelemetrySnapshot(90.0, 0.001, 8.0, 0.38, 0.45, 0.0, 0.0, 0.0, 2, target=tgt),
        TelemetrySnapshot(265.0, 0.014, 34.0, 0.78, 0.68, 0.0, 0.0, 5.0, 2, target=tgt),
        TelemetrySnapshot(290.0, 0.018, 38.0, 0.82, 0.70, 0.0, 0.0, 6.0, 2, target=tgt),
        TelemetrySnapshot(155.0, 0.004, 15.0, 0.54, 0.55, 0.0, 0.0, 1.0, 3, target=tgt),
        TelemetrySnapshot(115.0, 0.001, 9.0, 0.45, 0.49, 0.0, 0.0, 0.0, 4, target=tgt),
    ]
