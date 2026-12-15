"""Dynamic request batching.

GPUs are throughput devices fed by a latency-sensitive queue. A batch of 1
wastes most of the hardware; a batch assembled by waiting for N requests adds
unbounded latency when traffic is thin. The scheduler here closes a batch on
whichever comes first: enough requests, or enough waiting.

That single rule is most of what "dynamic batching" means in practice, and the
tradeoff it encodes -- max_batch_size against max_wait_ms -- is the main knob
between a p99 SLA and a GPU utilisation target.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from typing import Any


@dataclass
class Request:
    payload: Any
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    enqueued_at: float = field(default_factory=time.perf_counter)
    result: Any = None
    error: str | None = None
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def queue_time_ms(self) -> float:
        return (time.perf_counter() - self.enqueued_at) * 1000

    def set_result(self, value: Any) -> None:
        self.result = value
        self._done.set()

    def set_error(self, message: str) -> None:
        self.error = message
        self._done.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)


class QueueFull(Exception):
    """Raised when admission control rejects a request.

    Rejecting fast is a feature. A request accepted into a queue it cannot be
    served from in time consumes memory, and is then served late to a client
    that has already given up.
    """


@dataclass
class BatchStats:
    batches: int = 0
    requests: int = 0
    total_batch_size: int = 0
    full_batches: int = 0      # closed because max_batch_size was reached
    timeout_batches: int = 0   # closed because max_wait_ms elapsed
    rejected: int = 0

    @property
    def mean_batch_size(self) -> float:
        return self.total_batch_size / self.batches if self.batches else 0.0

    @property
    def fill_rate(self) -> float:
        """Share of batches that closed full. Low means traffic is too thin
        for the configured batch size, and max_wait_ms is doing the work."""
        return self.full_batches / self.batches if self.batches else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "batches": self.batches,
            "requests": self.requests,
            "mean_batch_size": round(self.mean_batch_size, 3),
            "fill_rate": round(self.fill_rate, 3),
            "full_batches": self.full_batches,
            "timeout_batches": self.timeout_batches,
            "rejected": self.rejected,
        }


class DynamicBatcher:
    """Collects requests into batches and runs them through a batch function.

    The batch function takes a list of payloads and must return a list of
    results of the same length. If it raises, every request in that batch gets
    the error -- one bad request poisoning its batch-mates is a real property
    of batched inference and is surfaced rather than hidden.
    """

    def __init__(
        self,
        batch_fn: Callable[[list[Any]], list[Any]],
        *,
        max_batch_size: int = 16,
        max_wait_ms: float = 10.0,
        max_queue_size: int = 1000,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")

        self.batch_fn = batch_fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue: Queue[Request] = Queue(maxsize=max_queue_size)
        self.stats = BatchStats()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    # --------------------------------------------------------------- control
    def start(self) -> DynamicBatcher:
        if self._worker is not None:
            raise RuntimeError("batcher already started")
        self._stop.clear()
        self._worker = threading.Thread(target=self._loop, daemon=True,
                                        name="dynamic-batcher")
        self._worker.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def __enter__(self) -> DynamicBatcher:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # --------------------------------------------------------------- submit
    def submit(self, payload: Any, timeout: float = 30.0) -> Any:
        """Enqueue and block until the result is ready."""
        req = Request(payload=payload)
        try:
            self.queue.put_nowait(req)
        except Full:
            with self._lock:
                self.stats.rejected += 1
            raise QueueFull(
                f"queue is full ({self.queue.maxsize} requests); "
                "rejecting rather than queueing a request that cannot be served in time"
            ) from None

        if not req.wait(timeout):
            raise TimeoutError(f"request {req.id} timed out after {timeout}s")
        if req.error is not None:
            raise RuntimeError(req.error)
        return req.result

    def submit_async(self, payload: Any) -> Request:
        """Enqueue and return immediately; caller waits on the Request."""
        req = Request(payload=payload)
        try:
            self.queue.put_nowait(req)
        except Full:
            with self._lock:
                self.stats.rejected += 1
            raise QueueFull("queue is full") from None
        return req

    # ----------------------------------------------------------------- loop
    def _collect_batch(self) -> list[Request]:
        """Close a batch on whichever comes first: size or deadline."""
        batch: list[Request] = []
        try:
            batch.append(self.queue.get(timeout=0.05))
        except Empty:
            return batch

        deadline = time.perf_counter() + self.max_wait_ms / 1000.0
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                batch.append(self.queue.get(timeout=remaining))
            except Empty:
                break
        return batch

    def _loop(self) -> None:
        while not self._stop.is_set():
            batch = self._collect_batch()
            if not batch:
                continue
            self._run_batch(batch)

        # Drain whatever is left so in-flight callers are not left blocked.
        while True:
            try:
                self._run_batch([self.queue.get_nowait()])
            except Empty:
                break

    def _run_batch(self, batch: list[Request]) -> None:
        with self._lock:
            self.stats.batches += 1
            self.stats.requests += len(batch)
            self.stats.total_batch_size += len(batch)
            if len(batch) >= self.max_batch_size:
                self.stats.full_batches += 1
            else:
                self.stats.timeout_batches += 1

        try:
            results = self.batch_fn([r.payload for r in batch])
            if len(results) != len(batch):
                raise ValueError(
                    f"batch_fn returned {len(results)} results for {len(batch)} requests"
                )
            for req, res in zip(batch, results, strict=True):
                req.set_result(res)
        except Exception as exc:  # noqa: BLE001
            # One failure fails the whole batch. That is a genuine property of
            # batched execution, not something to paper over.
            message = f"{type(exc).__name__}: {exc}"
            for req in batch:
                req.set_error(message)
        finally:
            for _ in batch:
                self.queue.task_done()
