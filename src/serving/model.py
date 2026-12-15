"""Model backends.

The server depends on a `Model` interface, not on a framework. That boundary
makes the serving layer -- batching, metrics, backpressure -- testable without
a GPU, and means swapping ONNX for PyTorch touches one file.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Any


class Model(ABC):
    name: str
    version: str

    @abstractmethod
    def predict_batch(self, inputs: list[Any]) -> list[Any]:
        """Run a batch. Must return one result per input, in order."""

    def warmup(self, n: int = 3) -> float:
        """Run dummy batches before serving traffic.

        The first inference after load is often 10-100x slower than the
        steady state -- lazy kernel compilation, allocator warmup, cache
        population. Without warmup that cost lands on a real user, and it
        lands on the p99.
        """
        start = time.perf_counter()
        for _ in range(n):
            try:
                self.predict_batch([self.dummy_input()])
            except Exception:  # noqa: BLE001 - warmup must never block startup
                break
        return (time.perf_counter() - start) * 1000

    def dummy_input(self) -> Any:
        return "warmup"


class SentimentModel(Model):
    """A deterministic lexicon classifier.

    Real enough to exercise the serving path end to end -- it batches, it
    takes measurable time, it can fail on bad input -- without a model
    download. The serving stack is the subject here, not the classifier.
    """

    name = "sentiment-lexicon"
    version = "1.0.0"

    POSITIVE = frozenset(
        ["good", "great", "excellent", "amazing", "love", "wonderful", "best", "fantastic", "happy", "perfect", "brilliant", "superb", "delightful", "positive", "win"]
    )
    NEGATIVE = frozenset(
        ["bad", "terrible", "awful", "hate", "worst", "horrible", "sad", "poor", "broken", "useless", "disappointing", "negative", "fail", "buggy", "slow"]
    )

    def __init__(self, latency_ms: float = 0.0) -> None:
        # Simulated per-batch cost, for benchmarking the scheduler honestly.
        self.latency_ms = latency_ms
        self.calls = 0

    def predict_batch(self, inputs: list[str]) -> list[dict]:
        self.calls += 1
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000.0)

        out = []
        for text in inputs:
            if not isinstance(text, str):
                raise TypeError(f"expected str, got {type(text).__name__}")
            tokens = text.lower().split()
            pos = sum(1 for t in tokens if t.strip(".,!?") in self.POSITIVE)
            neg = sum(1 for t in tokens if t.strip(".,!?") in self.NEGATIVE)
            total = pos + neg
            if total == 0:
                label, score = "neutral", 0.5
            elif pos > neg:
                label, score = "positive", 0.5 + 0.5 * (pos - neg) / total
            elif neg > pos:
                label, score = "negative", 0.5 + 0.5 * (neg - pos) / total
            else:
                label, score = "neutral", 0.5
            out.append({"label": label, "score": round(score, 4),
                        "tokens": len(tokens)})
        return out

    def dummy_input(self) -> str:
        return "this is a warmup sentence"


class EmbeddingModel(Model):
    """Deterministic hashing embeddings, for exercising batched vector paths."""

    name = "hash-embed"
    version = "1.0.0"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.calls = 0

    def predict_batch(self, inputs: list[str]) -> list[list[float]]:
        self.calls += 1
        out = []
        for text in inputs:
            vec = [0.0] * self.dim
            for token in text.lower().split():
                h = hashlib.blake2b(token.encode(), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % self.dim
                vec[idx] += 1.0 if h[4] % 2 == 0 else -1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([round(v / norm, 6) for v in vec])
        return out
