#!/usr/bin/env python
"""Measure the batching tradeoff: throughput against tail latency.

Runs a fixed offered load through the scheduler at several (max_batch_size,
max_wait_ms) settings and reports what each buys. The point is that there is
no universally correct setting -- only a position on a curve you should pick
deliberately.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from serving import DynamicBatcher, SentimentModel, percentile  # noqa: E402

TEXTS = [
    "this product is great and works wonderfully",
    "terrible experience, completely broken and useless",
    "it arrived on time in a cardboard box",
    "absolutely fantastic, the best purchase I have made",
    "disappointing quality and very slow delivery",
]


def run_config(max_batch_size: int, max_wait_ms: float, *, n_requests: int,
               concurrency: int, batch_latency_ms: float) -> dict:
    # Per-batch cost is fixed regardless of batch size, which is the property
    # that makes batching pay on a GPU.
    model = SentimentModel(latency_ms=batch_latency_ms)
    latencies: list[float] = []
    lock = threading.Lock()

    with DynamicBatcher(model.predict_batch, max_batch_size=max_batch_size,
                        max_wait_ms=max_wait_ms, max_queue_size=10_000) as batcher:
        def worker(n: int) -> None:
            for i in range(n):
                t0 = time.perf_counter()
                batcher.submit(TEXTS[i % len(TEXTS)], timeout=60)
                with lock:
                    latencies.append((time.perf_counter() - t0) * 1000)

        per_worker = n_requests // concurrency
        threads = [threading.Thread(target=worker, args=(per_worker,))
                   for _ in range(concurrency)]

        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - start

        stats = batcher.stats.as_dict()

    done = len(latencies)
    return {
        "max_batch_size": max_batch_size,
        "max_wait_ms": max_wait_ms,
        "requests": done,
        "wall_s": wall,
        "throughput_rps": done / wall if wall else 0.0,
        "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "mean_batch": stats["mean_batch_size"],
        "fill_rate": stats["fill_rate"],
        "model_calls": model.calls,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", type=int, default=24_000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--batch-latency-ms", type=float, default=8.0,
                    help="simulated per-batch inference cost")
    args = ap.parse_args()

    # The last two sizes deliberately exceed the default concurrency. A batch
    # larger than the number of in-flight requests can never fill, so it always
    # closes on the deadline instead of on size -- throughput stops improving
    # and latency grows by exactly the wait you configured. That turnover is
    # the most useful thing this benchmark shows, and it is invisible if every
    # batch size is below concurrency.
    configs = [(1, 0.0), (4, 5.0), (8, 5.0), (16, 10.0), (32, 20.0),
               (64, 50.0), (128, 50.0), (256, 50.0)]

    print(f"offered load: {args.requests:,} requests @ concurrency {args.concurrency}")
    print(f"per-batch model cost: {args.batch_latency_ms} ms (independent of batch size)\n")

    hdr = (f"{'batch':>6}{'wait_ms':>9}{'rps':>10}{'p50':>9}{'p95':>9}"
           f"{'p99':>9}{'avg_batch':>11}{'fill':>7}{'calls':>8}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for size, wait in configs:
        r = run_config(size, wait, n_requests=args.requests,
                       concurrency=args.concurrency,
                       batch_latency_ms=args.batch_latency_ms)
        rows.append(r)
        print(f"{r['max_batch_size']:>6}{r['max_wait_ms']:>9.1f}"
              f"{r['throughput_rps']:>10.1f}{r['p50_ms']:>9.2f}{r['p95_ms']:>9.2f}"
              f"{r['p99_ms']:>9.2f}{r['mean_batch']:>11.2f}{r['fill_rate']:>7.2f}"
              f"{r['model_calls']:>8}")

    baseline = rows[0]
    best = max(rows, key=lambda r: r["throughput_rps"])
    print(f"\nbaseline (no batching):  {baseline['throughput_rps']:.1f} rps, "
          f"p99 {baseline['p99_ms']:.1f} ms")
    print(f"best throughput:         {best['throughput_rps']:.1f} rps, "
          f"p99 {best['p99_ms']:.1f} ms  "
          f"(batch={best['max_batch_size']}, wait={best['max_wait_ms']}ms)")
    if baseline["throughput_rps"]:
        print(f"speedup:                 {best['throughput_rps']/baseline['throughput_rps']:.2f}x")
        print(f"p99 cost:                {best['p99_ms']/baseline['p99_ms']:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
