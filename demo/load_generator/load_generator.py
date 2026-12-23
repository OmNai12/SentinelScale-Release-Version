"""Traffic Load Generator & Fault Trigger for Minikube S1 Verification (Section V-B).

Replays Scenario S1 against `demo-service`:
  - Phase 1 (Warmup, 30s)   : Baseline 1x request rate (10 RPS)
  - Phase 2 (S1 Spike, 120s): Sudden 3x request-rate surge (30 RPS) + optional latency fault
  - Phase 3 (Recovery, 30s) : Return to baseline 1x request rate

Usage (after port-forwarding demo-service on Minikube `kubectl port-forward svc/demo-service 8080:8080`):
    python3 demo/load_generator/load_generator.py --target-url http://localhost:8080 --duration 120
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.error
import urllib.request


def _post_json(url: str, payload: dict) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=4.0) as resp:
        resp.read()


def _hit_checkout(base_url: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(f"{base_url}/checkout", timeout=4.0) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as err:
        return err.code, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return 599, (time.perf_counter() - t0) * 1000.0


def run_phase(base_url: str, label: str, rps: int, duration_seconds: int) -> None:
    print(f"[{label}] Driving {rps} req/s for {duration_seconds}s against {base_url}/checkout ...")
    with ThreadPoolExecutor(max_workers=max(4, rps * 2)) as pool:
        for sec in range(duration_seconds):
            sec_start = time.perf_counter()
            futures = [pool.submit(_hit_checkout, base_url) for _ in range(rps)]
            results = [f.result() for f in futures]
            errors = sum(1 for code, _ in results if code >= 500)
            latencies = sorted(lat for _, lat in results)
            p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0
            if sec % 5 == 0 or sec == duration_seconds - 1:
                print(
                    f"  t={sec:03d}s | rps={rps} | client_p95={p95:.0f}ms | "
                    f"5xx={errors}/{len(results)} ({(errors / max(1, len(results))) * 100:.1f}%)"
                )
            elapsed = time.perf_counter() - sec_start
            if elapsed < 1.0:
                time.sleep(1.0 - elapsed)


def main() -> int:
    parser = argparse.ArgumentParser(description="SentinelScale Minikube S1 3x Load Generator")
    parser.add_argument("--target-url", default="http://localhost:8080", help="Base URL of demo-service")
    parser.add_argument("--baseline-rps", type=int, default=10, help="Steady-state 1x RPS")
    parser.add_argument("--warmup-seconds", type=int, default=30, help="Baseline warmup duration")
    parser.add_argument("--duration", type=int, default=120, help="3x spike duration in seconds")
    parser.add_argument(
        "--inject-fault",
        action="store_true",
        help="Also call /fault/inject during the 3x spike to simulate downstream bottleneck",
    )
    args = parser.parse_args()
    base = args.target_url.rstrip("/")

    run_phase(base, "Phase 1: 1x Baseline Warmup", args.baseline_rps, args.warmup_seconds)
    if args.inject_fault:
        print("Injecting S1 latency (280ms) & 5xx (2.0%) bottleneck via /fault/inject ...")
        _post_json(
            f"{base}/fault/inject",
            {"added_latency_ms": 280.0, "jitter_ms": 40.0, "error_rate": 0.02},
        )
    try:
        run_phase(base, "Phase 2: S1 3x Load Spike", args.baseline_rps * 3, args.duration)
    finally:
        if args.inject_fault:
            print("Resetting fault profile via /fault/reset ...")
            _post_json(f"{base}/fault/reset", {})

    run_phase(base, "Phase 3: Post-Spike Cooldown", args.baseline_rps, 30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
