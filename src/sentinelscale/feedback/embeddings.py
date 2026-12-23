"""Local privacy-preserving embedding providers for telemetry context vectors (NFR-4).

Generates dense Float32[d] vectors from the normalized 8-signal snapshot and
target context without requiring external cloud API keys.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Protocol
import urllib.request

from sentinelscale.models import SIGNAL_NAMES
from sentinelscale.settings import QdrantConnectionConfig


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed(
        self,
        normalized_signals: dict[str, float],
        risk_score: float,
        context_text: str = "",
    ) -> list[float]: ...


class LocalHybridTelemetryEmbedder:
    """Zero-dependency local embedder encoding 8 normalized signals + domain profile + context hash.

    First 8 dimensions encode the exact normalized telemetry signals [0, 1];
    dimensions 8..11 encode Performance, Health, Reliability sub-scores and smoothed R_bar(t);
    remaining dimensions encode deterministic semantic features of target/symptom tokens.
    """

    def __init__(self, dimension: int = 16) -> None:
        if dimension < 12:
            raise ValueError("LocalHybridTelemetryEmbedder requires dimension >= 12")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(
        self,
        normalized_signals: dict[str, float],
        risk_score: float,
        context_text: str = "",
    ) -> list[float]:
        ordered = [float(normalized_signals.get(sig, 0.0)) for sig in SIGNAL_NAMES]
        perf_avg = (ordered[0] + ordered[1] + ordered[2]) / 3.0
        health_avg = (ordered[3] + ordered[4] + ordered[7]) / 3.0
        rel_avg = (ordered[5] + ordered[6]) / 2.0

        base = ordered + [perf_avg, health_avg, rel_avg, float(risk_score)]
        extra_needed = self._dimension - len(base)
        if extra_needed > 0:
            tokens = [t.lower() for t in context_text.split() if t.strip()]
            buckets = [0.0] * extra_needed
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = digest[0] % extra_needed
                sign = 1.0 if (digest[1] % 2 == 0) else -0.5
                buckets[idx] += 0.15 * sign
            base.extend(buckets)
        return l2_normalize(base[: self._dimension])


class SentenceTransformerEmbedder:
    """Local HuggingFace SentenceTransformers embedder (`all-MiniLM-L6-v2`, 384-dim)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

        self._model = SentenceTransformer(model_name)
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(
        self,
        normalized_signals: dict[str, float],
        risk_score: float,
        context_text: str = "",
    ) -> list[float]:
        summary = (
            f"risk={risk_score:.3f} "
            + " ".join(f"{k}={normalized_signals.get(k, 0.0):.3f}" for k in SIGNAL_NAMES)
            + f" {context_text}"
        )
        vec = self._model.encode(summary, normalize_embeddings=True)
        return [float(x) for x in vec.tolist()]


class OllamaEmbedder:
    """Local Ollama `/api/embeddings` embedder (`nomic-embed-text` or `llama3.1`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        dimension: int = 768,
        timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dimension = dimension
        self.timeout = timeout

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(
        self,
        normalized_signals: dict[str, float],
        risk_score: float,
        context_text: str = "",
    ) -> list[float]:
        prompt = (
            f"SentinelScale telemetry risk={risk_score:.3f}; "
            + ", ".join(f"{k}={normalized_signals.get(k, 0.0):.3f}" for k in SIGNAL_NAMES)
            + f"; {context_text}"
        )
        payload = json.dumps({"model": self.model, "prompt": prompt}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        embedding = [float(x) for x in body["embedding"]]
        self._dimension = len(embedding)
        return l2_normalize(embedding)


def create_embedder(
    qdrant_cfg: QdrantConnectionConfig,
    ollama_base_url: str = "http://localhost:11434",
) -> EmbeddingProvider:
    """Instantiate configured local embedding provider with safe fallback."""
    backend = qdrant_cfg.embedding_backend.lower()
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=qdrant_cfg.embedding_model)
    if backend == "ollama":
        return OllamaEmbedder(
            base_url=ollama_base_url,
            model=qdrant_cfg.embedding_model,
            dimension=qdrant_cfg.vector_dim,
        )
    return LocalHybridTelemetryEmbedder(dimension=max(12, qdrant_cfg.vector_dim))
