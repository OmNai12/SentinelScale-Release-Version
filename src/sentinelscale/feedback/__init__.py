"""Module 6: Feedback Logger & Qdrant RAG Store (FR-3, Table 3)."""

from sentinelscale.feedback.embeddings import (
    EmbeddingProvider,
    LocalHybridTelemetryEmbedder,
    OllamaEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from sentinelscale.feedback.store import (
    InMemoryIncidentStore,
    IncidentMemoryStore,
    QdrantIncidentStore,
    create_incident_store,
    seed_reference_incidents,
)

__all__ = [
    "EmbeddingProvider",
    "InMemoryIncidentStore",
    "IncidentMemoryStore",
    "LocalHybridTelemetryEmbedder",
    "OllamaEmbedder",
    "QdrantIncidentStore",
    "SentenceTransformerEmbedder",
    "create_embedder",
    "create_incident_store",
    "seed_reference_incidents",
]
