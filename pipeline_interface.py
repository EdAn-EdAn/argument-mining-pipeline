"""Sanitized pipeline interface and protocol definitions for Argument Mining.

Exposes the structural contracts for document-level corpus loading,
sliding-window contextual feature formatting, and claim classification
models without bundling proprietary training scripts, raw corpora, or
serialized model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class ContextWindowSample:
    """Single sentence wrapped with its immediate left/right neighbors."""

    prev_sentence: str
    target_sentence: str
    next_sentence: str
    label: int | None = None

    def format_bert_input(self) -> str:
        """Format the sliding window into the BERT-Tiny sequence string."""
        return (
            f"Prev: {self.prev_sentence.strip()} | "
            f"Target: {self.target_sentence.strip()} | "
            f"Next: {self.next_sentence.strip()}"
        )


@dataclass(frozen=True)
class ModelSpec:
    """Observed architectural specification for a benchmarked classifier."""

    name: str
    backbone: str
    input_representation: str
    feature_dim: int
    cpu_latency_ms: int


class DocumentCorpusLoader(Protocol):
    """Contract for leakage-free document-level train/test dataset loaders."""

    similarity_threshold: float

    def get_data_labelled_documents(
        self,
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[list[int]]]:
        """Return (train_docs, train_labels, test_docs, test_labels)."""
        ...


class ClaimClassifierProtocol(Protocol):
    """Contract shared across USE-based and Transformer claim classifiers."""

    spec: ModelSpec

    def build_context_windows(
        self, sentences: Sequence[str]
    ) -> list[ContextWindowSample]:
        """Construct sliding-window samples for a sequence of sentences."""
        ...

    def predict_proba(self, samples: Sequence[ContextWindowSample]) -> list[float]:
        """Return P(Claim) in [0.0, 1.0] for each contextualized sentence."""
        ...


def build_sliding_windows(sentences: Sequence[str]) -> list[ContextWindowSample]:
    """Create a 3-sentence sliding window (prev, target, next) per sentence."""
    windows: list[ContextWindowSample] = []
    total = len(sentences)
    for idx, target in enumerate(sentences):
        prev_sent = sentences[idx - 1] if idx > 0 else ""
        next_sent = sentences[idx + 1] if idx < total - 1 else ""
        windows.append(
            ContextWindowSample(
                prev_sentence=prev_sent,
                target_sentence=target,
                next_sentence=next_sent,
            )
        )
    return windows


BENCHMARK_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Logistic Regression Baseline",
        backbone="scikit-learn LogisticRegression (max_iter=1000)",
        input_representation="1536-D USE v4 [prev, target, next] (3 x 512)",
        feature_dim=1536,
        cpu_latency_ms=10,
    ),
    ModelSpec(
        name="Keras Contextual MLP",
        backbone="Dense(64, relu) -> Dropout(0.5) -> Dense(1, sigmoid)",
        input_representation="1536-D USE v4 [prev, target, next] (3 x 512)",
        feature_dim=1536,
        cpu_latency_ms=20,
    ),
    ModelSpec(
        name="Fine-Tuned BERT-Tiny (v6)",
        backbone="google/bert_uncased_L-2_H-128_A-2 (2L, 128H, 2A)",
        input_representation="Formatted sliding-window text (max_length=128)",
        feature_dim=128,
        cpu_latency_ms=50,
    ),
)
