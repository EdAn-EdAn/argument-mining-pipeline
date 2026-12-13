"""Sanitized inference API protocol for the AM Workspace Flask server.

Defines the request/response payloads and CPU inference contract for
``POST /api/analyze`` without exposing serialized model weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Protocol

ChunkLabel = Literal["Claim", "Not Claim"]


@dataclass(frozen=True)
class AnalyzeRequest:
    """JSON payload accepted by ``POST /api/analyze``."""

    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """Per-sentence classification result returned by the inference engine."""

    id: str
    type: ChunkLabel
    text: str
    confidence: float


@dataclass(frozen=True)
class DocumentMetrics:
    """Aggregate document-level claim statistics."""

    total_sentences: int
    claim_count: int
    confidence: str


@dataclass(frozen=True)
class AnalyzeResponse:
    """Full JSON response schema for ``POST /api/analyze``."""

    document_chunks: list[DocumentChunk]
    metrics: DocumentMetrics

    def to_dict(self) -> dict[str, object]:
        """Serialize the response into a JSON-compatible dictionary."""
        return asdict(self)


class InferenceEngineProtocol(Protocol):
    """Protocol for CPU-optimized BERT-Tiny claim inference services."""

    model_id: str
    max_length: int

    def tokenize_sentences(self, raw_text: str) -> list[str]:
        """Split raw document text into ordered sentences."""
        ...

    def analyze_document(self, request: AnalyzeRequest) -> AnalyzeResponse:
        """Classify every sentence in context and return chunks + metrics."""
        ...


DEFAULT_INFERENCE_CONFIG: dict[str, object] = {
    "endpoint": "/api/analyze",
    "method": "POST",
    "host": "127.0.0.1",
    "port": 8000,
    "model_architecture": "BertForSequenceClassification",
    "base_checkpoint": "google/bert_uncased_L-2_H-128_A-2",
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 512,
    "vocab_size": 30522,
    "max_length": 128,
    "device": "cpu",
}
