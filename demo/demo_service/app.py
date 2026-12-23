"""Fault-Injectable FastAPI Demo Microservice (`demo-service`, Section III-A & V-B).

Supports live latency injection, queue depth tracking, and up to 100% HTTP 5xx
error-rate injection while exposing Prometheus histograms/counters at `/metrics`.

Run locally:
    uvicorn demo.demo_service.app:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import random
import time

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

app = FastAPI(
    title="SentinelScale Fault-Injectable Demo Service",
    version="0.1.0",
)

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by demo-service",
    ["method", "endpoint", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency histogram in seconds",
    ["endpoint"],
    buckets=(0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 2.5),
)
APP_REQUEST_QUEUE_DEPTH = Gauge(
    "app_request_queue_depth",
    "Current in-flight concurrent request queue depth",
)


@dataclass
class FaultProfile:
    added_latency_ms: float = 45.0
    jitter_ms: float = 20.0
    error_rate: float = 0.001
    simulate_crash_loop: bool = False


FAULT_STATE = FaultProfile()


class FaultInjectionRequest(BaseModel):
    added_latency_ms: float = Field(default=280.0, ge=0.0, le=5000.0)
    jitter_ms: float = Field(default=35.0, ge=0.0, le=1000.0)
    error_rate: float = Field(default=0.025, ge=0.0, le=1.0)
    simulate_crash_loop: bool = False


@app.get("/healthz")
async def healthz() -> dict[str, object]:
    if FAULT_STATE.simulate_crash_loop:
        raise HTTPException(status_code=500, detail="Simulated pod crash loop probe failure")
    return {"status": "healthy", "fault_profile": asdict(FAULT_STATE)}


@app.post("/fault/inject")
async def inject_fault(req: FaultInjectionRequest) -> dict[str, object]:
    """Inject live p95 latency and/or HTTP 5xx error rate (up to 100%)."""
    FAULT_STATE.added_latency_ms = req.added_latency_ms
    FAULT_STATE.jitter_ms = req.jitter_ms
    FAULT_STATE.error_rate = req.error_rate
    FAULT_STATE.simulate_crash_loop = req.simulate_crash_loop
    return {"status": "fault_injected", "active_profile": asdict(FAULT_STATE)}


@app.post("/fault/reset")
async def reset_fault() -> dict[str, object]:
    """Restore baseline healthy latency (~55ms) and near-zero error rate."""
    FAULT_STATE.added_latency_ms = 45.0
    FAULT_STATE.jitter_ms = 20.0
    FAULT_STATE.error_rate = 0.001
    FAULT_STATE.simulate_crash_loop = False
    return {"status": "fault_reset", "active_profile": asdict(FAULT_STATE)}


@app.get("/checkout")
async def checkout() -> dict[str, object]:
    """Simulated latency-sensitive microservice endpoint monitored by SentinelScale."""
    APP_REQUEST_QUEUE_DEPTH.inc()
    t0 = time.perf_counter()
    status_code = "200"
    try:
        delay_ms = max(
            5.0,
            FAULT_STATE.added_latency_ms + random.uniform(0.0, FAULT_STATE.jitter_ms),
        )
        await asyncio.sleep(delay_ms / 1000.0)
        if random.random() < FAULT_STATE.error_rate:
            status_code = "503"
            raise HTTPException(status_code=503, detail="Injected downstream 5xx fault")
        return {"order_status": "confirmed", "latency_ms": round(delay_ms, 2)}
    finally:
        elapsed = time.perf_counter() - t0
        HTTP_REQUEST_DURATION_SECONDS.labels(endpoint="/checkout").observe(elapsed)
        HTTP_REQUESTS_TOTAL.labels(
            method="GET", endpoint="/checkout", status=status_code
        ).inc()
        APP_REQUEST_QUEUE_DEPTH.dec()


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
