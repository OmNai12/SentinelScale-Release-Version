"""Qdrant Vector Store & In-Memory RAG Backend (`incident_memory`, FR-3 & Table 3).

Persists incident telemetry vectors, YAML action plans, outcomes
(`committed`, `rolled_back`, `rejected_by_guardrail`), and post-action recovery
metrics so past incidents directly inform future agentic plans.
"""

from __future__ import annotations

import json
from typing import Any, Protocol
import urllib.request
import uuid

from sentinelscale.feedback.embeddings import (
    EmbeddingProvider,
    LocalHybridTelemetryEmbedder,
    cosine_similarity,
    create_embedder,
)
from sentinelscale.models import (
    ActionPlan,
    IncidentMemoryRecord,
    IncidentOutcome,
    RiskAssessment,
    TargetResource,
    utc_now_iso,
)
from sentinelscale.settings import QdrantConnectionConfig


class IncidentMemoryStore(Protocol):
    """Protocol for storing and retrieving episodic scaling incidents (Table 3)."""

    def ensure_collection(self) -> None: ...

    def record_incident(
        self,
        target: TargetResource,
        risk: RiskAssessment,
        action_plan: ActionPlan | dict[str, Any],
        outcome: IncidentOutcome,
        post_metrics: dict[str, Any] | None = None,
    ) -> IncidentMemoryRecord: ...

    def retrieve_similar(
        self,
        risk: RiskAssessment,
        target: TargetResource | None = None,
        top_k: int = 3,
    ) -> list[IncidentMemoryRecord]: ...

    def count(self) -> int: ...


def _build_context_text(target: TargetResource, elevated_signals: list[str]) -> str:
    return f"{target.kind} {target.name} {target.namespace} " + " ".join(elevated_signals)


class InMemoryIncidentStore:
    """In-memory vector store implementing exact cosine-similarity search over Table 3 records.

    Used for offline unit testing (NFR-5) and default local simulation before Qdrant is started.
    """

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self.embedder = embedder or LocalHybridTelemetryEmbedder(dimension=16)
        self._records: list[IncidentMemoryRecord] = []

    def ensure_collection(self) -> None:
        return None

    def record_incident(
        self,
        target: TargetResource,
        risk: RiskAssessment,
        action_plan: ActionPlan | dict[str, Any],
        outcome: IncidentOutcome,
        post_metrics: dict[str, Any] | None = None,
    ) -> IncidentMemoryRecord:
        plan_dict = (
            action_plan.to_yaml_dict()
            if isinstance(action_plan, ActionPlan)
            else dict(action_plan)
        )
        ctx = _build_context_text(target, risk.elevated_signals)
        vector = self.embedder.embed(risk.normalized_signals, risk.smoothed_risk, ctx)
        rec = IncidentMemoryRecord(
            id=str(uuid.uuid4()),
            vector=vector,
            timestamp=utc_now_iso(),
            target=target.to_dict(),
            risk_score=risk.smoothed_risk,
            risk_band=risk.band.value,
            normalized_signals=dict(risk.normalized_signals),
            action_plan=plan_dict,
            outcome=outcome,
            post_metrics=dict(post_metrics or {}),
        )
        self._records.append(rec)
        return rec

    def retrieve_similar(
        self,
        risk: RiskAssessment,
        target: TargetResource | None = None,
        top_k: int = 3,
    ) -> list[IncidentMemoryRecord]:
        if not self._records or top_k <= 0:
            return []
        tgt = target or TargetResource()
        ctx = _build_context_text(tgt, risk.elevated_signals)
        query_vec = self.embedder.embed(risk.normalized_signals, risk.smoothed_risk, ctx)

        scored: list[IncidentMemoryRecord] = []
        for rec in self._records:
            sim = cosine_similarity(query_vec, rec.vector)
            scored.append(
                IncidentMemoryRecord(
                    id=rec.id,
                    vector=rec.vector,
                    timestamp=rec.timestamp,
                    target=rec.target,
                    risk_score=rec.risk_score,
                    risk_band=rec.risk_band,
                    normalized_signals=rec.normalized_signals,
                    action_plan=rec.action_plan,
                    outcome=rec.outcome,
                    post_metrics=rec.post_metrics,
                    similarity_score=round(sim, 4),
                )
            )
        scored.sort(key=lambda item: item.similarity_score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._records)


class QdrantIncidentStore:
    """Live Qdrant Vector Database adapter for `incident_memory` (Table 3).

    ==========================================================================
    [PLUG-IN POINT 3] Connecting Local Qdrant
    --------------------------------------------------------------------------
    1. Start Qdrant via Docker or Minikube:
         `docker run -p 6333:6333 qdrant/qdrant:latest`
       OR apply `deploy/kubernetes/02-qdrant.yaml` on Minikube and port-forward 6333.
    2. Initialize the collection:
         `sentinelscale init-qdrant`
    3. Set `SENTINELSCALE_RAG_BACKEND=qdrant` and `SENTINELSCALE_QDRANT_URL=http://localhost:6333`.
    ==========================================================================

    Supports `qdrant-client` SDK when installed and falls back transparently to
    Qdrant's native REST API (`/collections/{name}`), so zero extra C-extensions are required.
    """

    def __init__(
        self,
        config: QdrantConnectionConfig,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder or create_embedder(config)
        self._sdk_client = None
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-untyped]

            self._sdk_client = QdrantClient(
                url=self.config.url,
                api_key=self.config.api_key or None,
                timeout=5.0,
            )
        except ImportError:
            self._sdk_client = None

    def _rest_request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        url = f"{self.config.url.rstrip('/')}{path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["api-key"] = self.config.api_key
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def ensure_collection(self) -> None:
        """Create Qdrant `incident_memory` collection with Cosine distance if absent."""
        dim = self.embedder.dimension
        name = self.config.collection_name
        if self._sdk_client is not None:
            from qdrant_client.http import models as qmodels  # type: ignore[import-untyped]

            existing = [c.name for c in self._sdk_client.get_collections().collections]
            if name not in existing:
                self._sdk_client.create_collection(
                    collection_name=name,
                    vectors_config=qmodels.VectorParams(
                        size=dim, distance=qmodels.Distance.COSINE
                    ),
                )
            return

        # Native Qdrant HTTP API fallback
        self._rest_request(
            "PUT",
            f"/collections/{name}",
            {"vectors": {"size": dim, "distance": "Cosine"}},
        )

    def record_incident(
        self,
        target: TargetResource,
        risk: RiskAssessment,
        action_plan: ActionPlan | dict[str, Any],
        outcome: IncidentOutcome,
        post_metrics: dict[str, Any] | None = None,
    ) -> IncidentMemoryRecord:
        plan_dict = (
            action_plan.to_yaml_dict()
            if isinstance(action_plan, ActionPlan)
            else dict(action_plan)
        )
        ctx = _build_context_text(target, risk.elevated_signals)
        vector = self.embedder.embed(risk.normalized_signals, risk.smoothed_risk, ctx)
        point_id = str(uuid.uuid4())
        rec = IncidentMemoryRecord(
            id=point_id,
            vector=vector,
            timestamp=utc_now_iso(),
            target=target.to_dict(),
            risk_score=risk.smoothed_risk,
            risk_band=risk.band.value,
            normalized_signals=dict(risk.normalized_signals),
            action_plan=plan_dict,
            outcome=outcome,
            post_metrics=dict(post_metrics or {}),
        )
        payload = rec.to_payload()

        if self._sdk_client is not None:
            from qdrant_client.http import models as qmodels  # type: ignore[import-untyped]

            self._sdk_client.upsert(
                collection_name=self.config.collection_name,
                points=[
                    qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
                ],
            )
        else:
            self._rest_request(
                "PUT",
                f"/collections/{self.config.collection_name}/points?wait=true",
                {"points": [{"id": point_id, "vector": vector, "payload": payload}]},
            )
        return rec

    def retrieve_similar(
        self,
        risk: RiskAssessment,
        target: TargetResource | None = None,
        top_k: int = 3,
    ) -> list[IncidentMemoryRecord]:
        tgt = target or TargetResource()
        ctx = _build_context_text(tgt, risk.elevated_signals)
        query_vec = self.embedder.embed(risk.normalized_signals, risk.smoothed_risk, ctx)

        raw_hits: list[tuple[str, float, dict[str, Any]]] = []
        if self._sdk_client is not None:
            if hasattr(self._sdk_client, "query_points"):
                res = self._sdk_client.query_points(
                    collection_name=self.config.collection_name,
                    query=query_vec,
                    limit=top_k,
                    with_payload=True,
                )
                for pt in res.points:
                    raw_hits.append((str(pt.id), float(pt.score), dict(pt.payload or {})))
            else:  # pragma: no cover - older qdrant-client compatibility
                pts = self._sdk_client.search(
                    collection_name=self.config.collection_name,
                    query_vector=query_vec,
                    limit=top_k,
                )
                for pt in pts:
                    raw_hits.append((str(pt.id), float(pt.score), dict(pt.payload or {})))
        else:
            resp = self._rest_request(
                "POST",
                f"/collections/{self.config.collection_name}/points/search",
                {"vector": query_vec, "limit": top_k, "with_payload": True},
            )
            for item in resp.get("result", []):
                raw_hits.append(
                    (
                        str(item.get("id", "")),
                        float(item.get("score", 0.0)),
                        dict(item.get("payload", {})),
                    )
                )

        records: list[IncidentMemoryRecord] = []
        for pid, score, payload in raw_hits:
            outcome_val = payload.get("outcome", IncidentOutcome.COMMITTED.value)
            records.append(
                IncidentMemoryRecord(
                    id=pid,
                    vector=query_vec,
                    timestamp=str(payload.get("timestamp", "")),
                    target=dict(payload.get("target", tgt.to_dict())),
                    risk_score=float(payload.get("risk_score", 0.0)),
                    risk_band=str(payload.get("risk_band", "MEDIUM")),
                    normalized_signals=dict(payload.get("normalized_signals", {})),
                    action_plan=dict(payload.get("action_plan", {})),
                    outcome=IncidentOutcome(outcome_val),
                    post_metrics=dict(payload.get("post_metrics", {})),
                    similarity_score=round(score, 4),
                )
            )
        return records

    def count(self) -> int:
        if self._sdk_client is not None:
            res = self._sdk_client.count(
                collection_name=self.config.collection_name, exact=True
            )
            return int(res.count)
        resp = self._rest_request(
            "POST",
            f"/collections/{self.config.collection_name}/points/count",
            {"exact": True},
        )
        return int(resp.get("result", {}).get("count", 0))


def seed_reference_incidents(
    store: IncidentMemoryStore, target: TargetResource | None = None
) -> None:
    """Seed two verified historical S1 load-spike incidents so initial RAG retrieval is populated."""
    from sentinelscale.models import RiskBand

    tgt = target or TargetResource()
    hist_risk_1 = RiskAssessment(
        normalized_signals={
            "p95_latency_ms": 0.7429,
            "error_rate_5xx": 0.3469,
            "queue_depth": 0.6897,
            "cpu_utilization": 0.5273,
            "memory_utilization": 0.36,
            "pod_restart_count": 0.0,
            "node_not_ready_events": 0.0,
            "throttling_events": 0.16,
        },
        instantaneous_risk=0.418,
        smoothed_risk=0.418,
        band=RiskBand.MEDIUM,
        previous_band=RiskBand.LOW,
        should_trigger=True,
        elevated_signals=["p95_latency_ms", "queue_depth", "cpu_utilization"],
    )
    store.record_incident(
        target=tgt,
        risk=hist_risk_1,
        action_plan={
            "action_plan": {
                "action_type": "scale",
                "target": tgt.to_dict(),
                "parameters": {"replicas_delta": 2, "max_surge": "25%"},
                "rationale": "Historical S1 3x traffic spike mitigated with +2 replicas in 15s.",
            }
        },
        outcome=IncidentOutcome.COMMITTED,
        post_metrics={"p95_latency_ms": 110.0, "error_rate_5xx": 0.002, "mttr_seconds": 15.0},
    )

    hist_risk_2 = RiskAssessment(
        normalized_signals={
            "p95_latency_ms": 0.8571,
            "error_rate_5xx": 0.4898,
            "queue_depth": 0.7931,
            "cpu_utilization": 0.60,
            "memory_utilization": 0.44,
            "pod_restart_count": 0.0,
            "node_not_ready_events": 0.0,
            "throttling_events": 0.24,
        },
        instantaneous_risk=0.495,
        smoothed_risk=0.495,
        band=RiskBand.MEDIUM,
        previous_band=RiskBand.MEDIUM,
        should_trigger=True,
        elevated_signals=["p95_latency_ms", "error_rate_5xx", "queue_depth", "cpu_utilization"],
    )
    store.record_incident(
        target=tgt,
        risk=hist_risk_2,
        action_plan={
            "action_plan": {
                "action_type": "scale",
                "target": tgt.to_dict(),
                "parameters": {"replicas_delta": 2, "max_surge": "25%"},
                "rationale": "Sustained checkout latency > 300ms & 5xx > 1.5%; +2 replicas restored SLO.",
            }
        },
        outcome=IncidentOutcome.COMMITTED,
        post_metrics={"p95_latency_ms": 118.0, "error_rate_5xx": 0.002, "mttr_seconds": 18.0},
    )


def create_incident_store(
    qdrant_cfg: QdrantConnectionConfig,
    ollama_base_url: str = "http://localhost:11434",
) -> IncidentMemoryStore:
    """Factory creating either live QdrantIncidentStore or offline InMemoryIncidentStore."""
    embedder = create_embedder(qdrant_cfg, ollama_base_url=ollama_base_url)
    if qdrant_cfg.backend.lower() == "qdrant":
        return QdrantIncidentStore(config=qdrant_cfg, embedder=embedder)
    return InMemoryIncidentStore(embedder=embedder)
