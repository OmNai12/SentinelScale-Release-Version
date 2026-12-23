"""SentinelScale Single-Command CLI (`sentinelscale`, FR-8).

Subcommands:
  - `sentinelscale run`               : Launch the continuous 15s closed-loop controller
  - `sentinelscale simulate`          : Replay Scenario S1-S5 offline and print Listing 2 trace
  - `sentinelscale check-connections` : Diagnose Minikube, Prometheus, Qdrant & Ollama readiness
  - `sentinelscale init-qdrant`       : Initialize `incident_memory` collection in local Qdrant
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import urllib.request

from sentinelscale.controller.pipeline import build_controller_from_settings
from sentinelscale.execution.canary import FakeKubernetesScaleClient
from sentinelscale.feedback.store import (
    QdrantIncidentStore,
    create_embedder,
    seed_reference_incidents,
)
from sentinelscale.models import TargetResource
from sentinelscale.settings import SentinelScaleSettings, load_settings
from sentinelscale.telemetry.collector import (
    FakeTelemetryProvider,
    build_scenario_snapshots,
)


def _parse_interval_seconds(raw: str) -> int:
    cleaned = raw.strip().lower().removesuffix("s")
    val = int(cleaned)
    if val < 1:
        raise ValueError("Poll interval must be >= 1 second")
    return val


def _probe_http(url: str, timeout: float = 2.0) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, f"HTTP {resp.status} OK ({url})"
    except Exception as exc:
        return False, f"Unreachable ({url}) — {exc}"


def cmd_check_connections(settings: SentinelScaleSettings) -> int:
    """Print live readiness diagnostics for Minikube, Prometheus, Qdrant, and Ollama."""
    print("=" * 76)
    print("SentinelScale Integration Readiness Check")
    print("=" * 76)

    # 1. Kubernetes / Minikube
    kube_path = Path(os.path.expanduser(settings.kubernetes.kubeconfig_path))
    k8s_exists = kube_path.exists()
    print(
        f"[1] Kubernetes / Minikube (mode={settings.kubernetes.mode}, context={settings.kubernetes.context}):\n"
        f"    kubeconfig: {kube_path} -> {'FOUND' if k8s_exists else 'NOT FOUND (run `minikube start`)'}"
    )

    # 2. Prometheus
    prom_ok, prom_detail = _probe_http(f"{settings.prometheus.url.rstrip('/')}/-/ready")
    print(
        f"[2] Prometheus Metrics    (mode={settings.prometheus.mode}):\n"
        f"    status: {'LIVE' if prom_ok else 'OFFLINE'} — {prom_detail}"
    )

    # 3. Qdrant Vector Store
    qd_ok, qd_detail = _probe_http(f"{settings.qdrant.url.rstrip('/')}/collections")
    print(
        f"[3] Qdrant RAG Vector DB  (backend={settings.qdrant.backend}, collection={settings.qdrant.collection_name}):\n"
        f"    status: {'LIVE' if qd_ok else 'OFFLINE'} — {qd_detail}"
    )

    # 4. Local Ollama (Llama 3.1)
    ol_ok, ol_detail = _probe_http(f"{settings.planner.ollama_base_url.rstrip('/')}/api/tags")
    print(
        f"[4] Ollama + CrewAI LLM   (mode={settings.planner.mode}, model={settings.planner.ollama_model}):\n"
        f"    status: {'LIVE' if ol_ok else 'OFFLINE (FR-8 Deterministic Rule Fallback ACTIVE)'} — {ol_detail}"
    )
    print("=" * 76)
    print("Tip: Edit `.env` or `configs/sentinelscale.yaml` once Minikube & Qdrant are started.")
    return 0


def cmd_init_qdrant(settings: SentinelScaleSettings, seed: bool = True) -> int:
    """Create `incident_memory` collection in Qdrant and optionally seed S1 precedents."""
    embedder = create_embedder(settings.qdrant, ollama_base_url=settings.planner.ollama_base_url)
    store = QdrantIncidentStore(config=settings.qdrant, embedder=embedder)
    try:
        store.ensure_collection()
        if seed and store.count() == 0:
            target = TargetResource(
                kind=settings.controller.target_kind,
                name=settings.controller.target_name,
                namespace=settings.controller.target_namespace,
            )
            seed_reference_incidents(store, target=target)
        print(
            f"Qdrant collection '{settings.qdrant.collection_name}' ready at {settings.qdrant.url} "
            f"(dim={embedder.dimension}, total_records={store.count()})."
        )
        return 0
    except Exception as exc:
        print(
            f"Could not connect to Qdrant at {settings.qdrant.url}: {exc}\n"
            "Start Qdrant first (`docker compose -f docker-compose.local.yml up -d qdrant` "
            "or `kubectl apply -f deploy/kubernetes/02-qdrant.yaml`).",
            file=sys.stderr,
        )
        return 1


def cmd_simulate(settings: SentinelScaleSettings, scenario: str) -> int:
    """Replay Scenario S1-S5 through the full 12-step controller pipeline offline."""
    target = TargetResource(
        kind=settings.controller.target_kind,
        name=settings.controller.target_name,
        namespace=settings.controller.target_namespace,
    )
    snapshots = build_scenario_snapshots(scenario=scenario, target=target)
    k8s_fake = FakeKubernetesScaleClient(initial_replicas=2)
    telemetry_fake = FakeTelemetryProvider(
        snapshots=snapshots, replica_reader=k8s_fake.get_replicas
    )

    # Note: Snapshot #4 is consumed inside CanaryExecutionEngine observation during tick 3,
    # so 4 outer ticks process all 5 snapshots (t=0s, t=15s, t=30s+canary, t=45s recovery).
    controller = build_controller_from_settings(
        settings=settings,
        telemetry_override=telemetry_fake,
        k8s_override=k8s_fake,
        seed_memory=True,
        fast_simulation_sleep=True,
    )

    print(
        f"$ sentinelscale simulate --scenario {scenario.upper()} "
        f"--namespace {target.namespace} --deployment {target.name}"
    )
    print("-" * 76)
    controller.run_loop(max_ticks=4, sleep_between_ticks=False, log_callback=print)
    print("-" * 76)
    print(
        f"Simulation complete: final_replicas={k8s_fake.get_replicas(target)} | "
        f"incident_memory_records={controller.incident_store.count()}"
    )
    return 0


def cmd_run(
    settings: SentinelScaleSettings,
    namespace: str | None,
    deployment: str | None,
    interval_raw: str | None,
    ticks: int | None,
    no_sleep: bool,
) -> int:
    """Launch the SentinelScale 12-step closed-loop controller (`sentinelscale run`)."""
    ctrl_cfg = settings.controller
    if namespace:
        ctrl_cfg = replace(ctrl_cfg, target_namespace=namespace)
    if deployment:
        ctrl_cfg = replace(ctrl_cfg, target_name=deployment)
    if interval_raw:
        ctrl_cfg = replace(ctrl_cfg, poll_interval_seconds=_parse_interval_seconds(interval_raw))
    updated_settings = replace(settings, controller=ctrl_cfg)

    # When running in mock mode for a bounded number of ticks, preload S1 load-spike trace
    telemetry_override = None
    k8s_override = None
    if updated_settings.prometheus.mode == "mock" and updated_settings.kubernetes.mode == "mock":
        target = TargetResource(
            kind=ctrl_cfg.target_kind,
            name=ctrl_cfg.target_name,
            namespace=ctrl_cfg.target_namespace,
        )
        k8s_override = FakeKubernetesScaleClient(initial_replicas=2)
        telemetry_override = FakeTelemetryProvider(
            snapshots=build_scenario_snapshots("S1", target=target),
            replica_reader=k8s_override.get_replicas,
        )

    controller = build_controller_from_settings(
        settings=updated_settings,
        telemetry_override=telemetry_override,
        k8s_override=k8s_override,
        seed_memory=True,
        fast_simulation_sleep=no_sleep,
    )
    print(
        f"SentinelScale Controller active | target={ctrl_cfg.target_namespace}/"
        f"{ctrl_cfg.target_kind}/{ctrl_cfg.target_name} | interval={ctrl_cfg.poll_interval_seconds}s "
        f"| k8s={updated_settings.kubernetes.mode} | prom={updated_settings.prometheus.mode} "
        f"| rag={updated_settings.qdrant.backend} | planner={updated_settings.planner.mode}"
    )
    try:
        controller.run_loop(
            max_ticks=ticks,
            sleep_between_ticks=not no_sleep,
            log_callback=print,
        )
    except KeyboardInterrupt:
        print("\nSentinelScale controller stopped cleanly.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sentinelscale",
        description="SentinelScale: An Agentic, Fault-Aware Auto-Scaler for Cloud Clusters",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML settings file (default: configs/sentinelscale.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Launch the 15s closed-loop SentinelScale controller")
    run_p.add_argument("--namespace", type=str, default=None, help="Target Kubernetes namespace")
    run_p.add_argument("--deployment", type=str, default=None, help="Target Deployment name")
    run_p.add_argument("--interval", type=str, default=None, help="Scrape interval (e.g., 15s)")
    run_p.add_argument(
        "--ticks", type=int, default=None, help="Optional max ticks before exiting"
    )
    run_p.add_argument(
        "--no-sleep",
        action="store_true",
        help="Skip real-time sleep delays (useful for local dry-run verification)",
    )

    sim_p = sub.add_parser(
        "simulate", help="Replay Scenario S1-S5 offline through the 12-step pipeline"
    )
    sim_p.add_argument(
        "--scenario",
        type=str,
        default="S1",
        choices=["S1", "S2", "S3", "S4", "S5", "s1", "s2", "s3", "s4", "s5"],
        help="Benchmark scenario to replay (S1=Load Spike, S2=Diurnal, S3=Noisy Neighbor, S4=Node Degrad, S5=Crash Loop)",
    )

    sub.add_parser(
        "check-connections",
        help="Check readiness of Minikube, Prometheus, Qdrant, and local Ollama",
    )

    init_p = sub.add_parser(
        "init-qdrant", help="Create `incident_memory` collection in Qdrant vector DB"
    )
    init_p.add_argument(
        "--no-seed",
        action="store_true",
        help="Create empty collection without seeding reference S1 incidents",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(args.config)

    if args.command == "check-connections":
        return cmd_check_connections(settings)
    if args.command == "init-qdrant":
        return cmd_init_qdrant(settings, seed=not args.no_seed)
    if args.command == "simulate":
        return cmd_simulate(settings, scenario=args.scenario)
    if args.command == "run":
        return cmd_run(
            settings=settings,
            namespace=args.namespace,
            deployment=args.deployment,
            interval_raw=args.interval,
            ticks=args.ticks,
            no_sleep=args.no_sleep,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
