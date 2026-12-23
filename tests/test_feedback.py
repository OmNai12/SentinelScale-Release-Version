"""Unit tests for Module 6: Feedback Logger & Qdrant RAG Store (FR-3, Table 3)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sentinelscale.feedback.embeddings import (
    LocalHybridTelemetryEmbedder,
    cosine_similarity,
)
from sentinelscale.feedback.store import (
    InMemoryIncidentStore,
    QdrantIncidentStore,
    create_incident_store,
    seed_reference_incidents,
)
from sentinelscale.models import (
    IncidentOutcome,
    RiskAssessment,
    RiskBand,
    TargetResource,
)
from sentinelscale.settings import QdrantConnectionConfig


def _sample_risk(
    lat: float = 0.80,
    err: float = 0.50,
    restarts: float = 0.0,
    score: float = 0.48,
) -> RiskAssessment:
    return RiskAssessment(
        normalized_signals={
            "p95_latency_ms": lat,
            "error_rate_5xx": err,
            "queue_depth": 0.70,
            "cpu_utilization": 0.55,
            "memory_utilization": 0.40,
            "pod_restart_count": restarts,
            "node_not_ready_events": 0.0,
            "throttling_events": 0.10,
        },
        instantaneous_risk=score,
        smoothed_risk=score,
        band=RiskBand.MEDIUM,
        previous_band=RiskBand.LOW,
        should_trigger=True,
        elevated_signals=["p95_latency_ms", "error_rate_5xx", "queue_depth"],
    )


class TestFeedbackAndQdrantRAG(unittest.TestCase):
    def test_local_hybrid_embedder_produces_unit_norm_vectors(self) -> None:
        emb = LocalHybridTelemetryEmbedder(dimension=16)
        vec = emb.embed(_sample_risk().normalized_signals, 0.48, "Deployment demo-service")
        self.assertEqual(len(vec), 16)
        norm = math.sqrt(sum(v * v for v in vec))
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_embedder_rejects_too_small_dimension(self) -> None:
        with self.assertRaises(ValueError):
            LocalHybridTelemetryEmbedder(dimension=8)

    def test_cosine_similarity_identical_vectors_is_one(self) -> None:
        emb = LocalHybridTelemetryEmbedder(dimension=16)
        v = emb.embed(_sample_risk().normalized_signals, 0.48, "demo-service")
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=5)

    def test_in_memory_store_round_trip_and_table_3_payload(self) -> None:
        store = InMemoryIncidentStore()
        tgt = TargetResource("Deployment", "demo-service", "default")
        rec = store.record_incident(
            target=tgt,
            risk=_sample_risk(),
            action_plan={"action_plan": {"action_type": "scale", "parameters": {"replicas_delta": 2}}},
            outcome=IncidentOutcome.COMMITTED,
            post_metrics={"p95_latency_ms": 115.0, "mttr_seconds": 15.0},
        )
        self.assertEqual(store.count(), 1)
        payload = rec.to_payload()
        for expected_col in ("id", "timestamp", "target", "risk_score", "action_plan", "outcome", "post_metrics"):
            self.assertIn(expected_col, payload)
        self.assertEqual(payload["outcome"], "committed")

    def test_semantic_retrieval_ranks_matching_fault_higher(self) -> None:
        store = InMemoryIncidentStore()
        tgt = TargetResource("Deployment", "demo-service", "default")
        # Incident A: Load spike (high latency, 0 restarts)
        store.record_incident(
            target=tgt,
            risk=_sample_risk(lat=0.85, err=0.45, restarts=0.0, score=0.46),
            action_plan={"action_plan": {"rationale": "load spike"}},
            outcome=IncidentOutcome.COMMITTED,
        )
        # Incident B: Crash loop (low latency norm, max restarts)
        crash_risk = RiskAssessment(
            normalized_signals={
                "p95_latency_ms": 0.10,
                "error_rate_5xx": 0.90,
                "queue_depth": 0.05,
                "cpu_utilization": 0.05,
                "memory_utilization": 0.20,
                "pod_restart_count": 1.0,
                "node_not_ready_events": 1.0,
                "throttling_events": 0.0,
            },
            instantaneous_risk=0.41,
            smoothed_risk=0.41,
            band=RiskBand.MEDIUM,
            previous_band=RiskBand.LOW,
            should_trigger=True,
            elevated_signals=["pod_restart_count", "node_not_ready_events"],
        )
        store.record_incident(
            target=tgt,
            risk=crash_risk,
            action_plan={"action_plan": {"rationale": "crash loop"}},
            outcome=IncidentOutcome.ROLLED_BACK,
        )

        hits = store.retrieve_similar(_sample_risk(lat=0.82, err=0.44, restarts=0.0), tgt, top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].action_plan["action_plan"]["rationale"], "load spike")
        self.assertGreater(hits[0].similarity_score, hits[1].similarity_score)

    def test_retrieve_similar_empty_store_returns_empty_list(self) -> None:
        store = InMemoryIncidentStore()
        self.assertEqual(store.retrieve_similar(_sample_risk(), top_k=3), [])

    def test_seed_reference_incidents_populates_two_s1_records(self) -> None:
        store = InMemoryIncidentStore()
        seed_reference_incidents(store)
        self.assertEqual(store.count(), 2)

    def test_create_incident_store_factory_selects_backend(self) -> None:
        mem_store = create_incident_store(QdrantConnectionConfig(backend="memory"))
        self.assertIsInstance(mem_store, InMemoryIncidentStore)
        qd_store = create_incident_store(QdrantConnectionConfig(backend="qdrant"))
        self.assertIsInstance(qd_store, QdrantIncidentStore)

    def test_qdrant_rest_fallback_ensure_upsert_and_search(self) -> None:
        rest_calls: list[tuple[str, str]] = []

        class StubQdrantStore(QdrantIncidentStore):
            def __init__(self) -> None:
                super().__init__(QdrantConnectionConfig(backend="qdrant"))
                self._sdk_client = None

            def _rest_request(self, method: str, path: str, body: dict | None = None) -> dict:
                rest_calls.append((method, path))
                if path.endswith("/points/search"):
                    return {
                        "result": [
                            {
                                "id": "uuid-1",
                                "score": 0.91,
                                "payload": {
                                    "timestamp": "2026-12-23T00:00:00+00:00",
                                    "target": {"kind": "Deployment", "name": "demo-service", "namespace": "default"},
                                    "risk_score": 0.52,
                                    "risk_band": "MEDIUM",
                                    "action_plan": {"action_plan": {"parameters": {"replicas_delta": 2}}},
                                    "outcome": "committed",
                                    "post_metrics": {"mttr_seconds": 15.0},
                                },
                            }
                        ]
                    }
                if path.endswith("/points/count"):
                    return {"result": {"count": 1}}
                return {"status": "ok"}

        stub = StubQdrantStore()
        stub.ensure_collection()
        stub.record_incident(
            TargetResource(), _sample_risk(), {"action_plan": {}}, IncidentOutcome.COMMITTED
        )
        found = stub.retrieve_similar(_sample_risk(), top_k=2)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].similarity_score, 0.91)
        self.assertEqual(stub.count(), 1)
        self.assertGreaterEqual(len(rest_calls), 4)

    def test_outcomes_cover_committed_rolled_back_and_rejected(self) -> None:
        store = InMemoryIncidentStore()
        tgt = TargetResource()
        for outcome in (
            IncidentOutcome.COMMITTED,
            IncidentOutcome.ROLLED_BACK,
            IncidentOutcome.REJECTED_BY_GUARDRAIL,
        ):
            rec = store.record_incident(tgt, _sample_risk(), {"action_plan": {}}, outcome)
            self.assertEqual(rec.outcome, outcome)
        self.assertEqual(store.count(), 3)


if __name__ == "__main__":
    unittest.main()
