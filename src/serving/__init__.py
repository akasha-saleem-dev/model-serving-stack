"""model-serving-stack: batching, metrics and backpressure for model inference."""
from .batching import BatchStats, DynamicBatcher, QueueFull, Request
from .metrics import Histogram, MetricsRegistry, percentile
from .model import EmbeddingModel, Model, SentimentModel
from .reliability import (
    AdmissionController,
    CircuitBreaker,
    CircuitOpen,
    CircuitState,
)

__version__ = "0.3.0"
__all__ = [
    "AdmissionController", "BatchStats", "CircuitBreaker", "CircuitOpen",
    "CircuitState", "DynamicBatcher", "EmbeddingModel", "Histogram",
    "MetricsRegistry", "Model", "QueueFull", "Request", "SentimentModel",
    "percentile",
]
