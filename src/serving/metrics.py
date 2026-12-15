"""Latency metrics with correct percentiles.

Mean latency is the least useful number in serving: it hides the tail that
users actually experience and that SLAs are written against. This module keeps
a bounded reservoir per metric and reports p50/p90/p95/p99, plus a Prometheus
text exposition so the same numbers reach a dashboard.
"""
from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile.

    Nearest-rank is the common shortcut and it quantises badly on small
    samples -- with 20 observations the p99 and the max are the same number,
    which makes a tail regression invisible.
    """
    if not values:
        return 0.0
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0,1], got {p}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = p * (len(ordered) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return ordered[int(idx)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


@dataclass
class Histogram:
    """Bounded reservoir of observations.

    The window is capped so a long-running process does not accumulate memory
    forever. The tradeoff is that percentiles describe the recent past rather
    than all time, which for a serving SLA is what you want anyway.
    """

    name: str
    window: int = 10_000
    values: deque = field(default_factory=lambda: deque(maxlen=10_000))
    count: int = 0
    total: float = 0.0

    def __post_init__(self) -> None:
        self.values = deque(maxlen=self.window)

    def observe(self, value: float) -> None:
        self.values.append(value)
        self.count += 1
        self.total += value

    def snapshot(self) -> dict[str, float]:
        vals = list(self.values)
        if not vals:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0,
                    "p95": 0.0, "p99": 0.0, "max": 0.0, "min": 0.0}
        return {
            "count": self.count,
            "mean": self.total / self.count,
            "p50": percentile(vals, 0.50),
            "p90": percentile(vals, 0.90),
            "p95": percentile(vals, 0.95),
            "p99": percentile(vals, 0.99),
            "max": max(vals),
            "min": min(vals),
        }


class MetricsRegistry:
    """Thread-safe counters, gauges and histograms."""

    def __init__(self) -> None:
        self._counters: dict[str, float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, Histogram] = {}
        self._lock = threading.Lock()
        self._started = time.time()

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self._counters[self._key(name, labels)] += value

    def gauge(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self._gauges[self._key(name, labels)] = value

    def observe(self, name: str, value: float, **labels) -> None:
        key = self._key(name, labels)
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = Histogram(name=key)
            self._histograms[key].observe(value)

    @contextmanager
    def timer(self, name: str, **labels):
        """Time a block in milliseconds, recording even if it raises."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - start) * 1000, **labels)

    @staticmethod
    def _key(name: str, labels: dict) -> str:
        if not labels:
            return name
        parts = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f"{name}{{{parts}}}"

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "uptime_s": round(time.time() - self._started, 2),
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": {k: h.snapshot() for k, h in self._histograms.items()},
            }

    def prometheus(self) -> str:
        """Render Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            for key, value in sorted(self._counters.items()):
                base = key.split("{")[0]
                lines.append(f"# TYPE {base} counter")
                lines.append(f"{key} {value}")
            for key, value in sorted(self._gauges.items()):
                base = key.split("{")[0]
                lines.append(f"# TYPE {base} gauge")
                lines.append(f"{key} {value}")
            for key, hist in sorted(self._histograms.items()):
                snap = hist.snapshot()
                base = key.split("{")[0]
                lines.append(f"# TYPE {base} summary")
                inner = key[len(base):].strip("{}")
                sep = "," if inner else ""
                for q, field_name in (("0.5", "p50"), ("0.9", "p90"),
                                      ("0.95", "p95"), ("0.99", "p99")):
                    lines.append(
                        f'{base}{{{inner}{sep}quantile="{q}"}} {snap[field_name]:.6f}'
                    )
                lines.append(f"{base}_sum{{{inner}}} {hist.total:.6f}".replace("{}", ""))
                lines.append(f"{base}_count{{{inner}}} {hist.count}".replace("{}", ""))
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
