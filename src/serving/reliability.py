"""Circuit breaking and admission control.

Both exist to answer the same question: what should the service do when it is
already failing? Retrying into a dying dependency and queueing requests that
cannot be served in time both make an outage worse.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from enum import Enum


class CircuitState(str, Enum):
    CLOSED = "closed"        # normal operation
    OPEN = "open"            # failing fast, not calling the dependency
    HALF_OPEN = "half_open"  # probing with a single request


class CircuitOpen(Exception):
    pass


class CircuitBreaker:
    """Trips after a failure threshold, then probes before closing again.

    The half-open state is the part people skip, and it is the part that
    matters: going straight from open to closed sends the full load back at a
    dependency that has had no chance to recover, which re-trips it
    immediately. Half-open admits exactly one probe.
    """

    def __init__(self, *, failure_threshold: int = 5, recovery_timeout: float = 30.0,
                 success_threshold: int = 2, window: int = 20) -> None:
        if failure_threshold <= 0 or success_threshold <= 0:
            raise ValueError("thresholds must be positive")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be positive")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self.state = CircuitState.CLOSED
        self._results: deque[bool] = deque(maxlen=window)
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()
        self.trips = 0

    @property
    def failure_rate(self) -> float:
        if not self._results:
            return 0.0
        return sum(1 for ok in self._results if not ok) / len(self._results)

    def _can_attempt(self) -> bool:
        if self.state is CircuitState.CLOSED:
            return True
        if self.state is CircuitState.OPEN:
            if time.monotonic() - self._opened_at >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                self._consecutive_successes = 0
                return True
            return False
        return True  # HALF_OPEN: let the probe through

    def record_success(self) -> None:
        with self._lock:
            self._results.append(True)
            self._consecutive_failures = 0
            if self.state is CircuitState.HALF_OPEN:
                self._consecutive_successes += 1
                if self._consecutive_successes >= self.success_threshold:
                    self.state = CircuitState.CLOSED
                    self._consecutive_successes = 0

    def record_failure(self) -> None:
        with self._lock:
            self._results.append(False)
            self._consecutive_failures += 1
            if self.state is CircuitState.HALF_OPEN:
                # A failed probe means the dependency is still unwell.
                self.state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self.trips += 1
            elif self._consecutive_failures >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self.trips += 1

    def call(self, fn, *args, **kwargs):
        with self._lock:
            if not self._can_attempt():
                raise CircuitOpen(
                    f"circuit open; retry in "
                    f"{self.recovery_timeout - (time.monotonic() - self._opened_at):.1f}s"
                )
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result

    def snapshot(self) -> dict:
        return {"state": self.state.value, "failure_rate": round(self.failure_rate, 3),
                "consecutive_failures": self._consecutive_failures, "trips": self.trips}


class AdmissionController:
    """Rejects load above a concurrency limit.

    Serving more concurrent requests than the hardware supports does not serve
    them faster -- it serves all of them slower, and pushes every percentile
    past its SLA at once. Shedding the excess keeps the admitted requests fast.
    """

    def __init__(self, max_concurrent: int = 64) -> None:
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.max_concurrent = max_concurrent
        self._in_flight = 0
        self._lock = threading.Lock()
        self.admitted = 0
        self.rejected = 0

    def try_acquire(self) -> bool:
        with self._lock:
            if self._in_flight >= self.max_concurrent:
                self.rejected += 1
                return False
            self._in_flight += 1
            self.admitted += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def utilisation(self) -> float:
        return self._in_flight / self.max_concurrent

    def snapshot(self) -> dict:
        return {"in_flight": self._in_flight, "max_concurrent": self.max_concurrent,
                "utilisation": round(self.utilisation, 3),
                "admitted": self.admitted, "rejected": self.rejected}
