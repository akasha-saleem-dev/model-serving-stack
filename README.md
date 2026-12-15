# model-serving-stack

Production serving infrastructure for model inference: dynamic batching, correct tail
latency metrics, circuit breaking and load shedding. **10.8× throughput** over
unbatched serving on the bundled benchmark.

[![CI](https://github.com/akasha-saleem/model-serving-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/akasha-saleem/model-serving-stack/actions)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-54%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why this exists

A model behind `@app.post("/predict")` that calls `model(x)` directly works until it
meets traffic. Then: the GPU runs at batch size 1 and wastes most of its throughput,
the mean latency looks fine while the p99 is five times worse, a slow dependency
takes the whole service down, and overload makes every request slow instead of
rejecting some.

This project is the layer that handles those four, ~900 lines, with 54 tests.

## Measured results

`python benchmarks/batching_benchmark.py` — 480 requests, concurrency 24, per-batch
model cost 8 ms (fixed regardless of batch size, as on a GPU):

| max_batch | max_wait_ms | throughput | p50 | p95 | p99 | avg batch | fill rate |
|----------:|------------:|-----------:|----:|----:|----:|----------:|----------:|
| 1 (none)  |         0.0 |  112.9 rps | 212.35 | 215.15 | 216.02 | 1.00 | 1.00 |
| 4         |         5.0 |  448.0 rps |  53.32 |  54.96 |  55.26 | 4.00 | 1.00 |
| 8         |         5.0 |  849.0 rps |  26.63 |  27.78 |  28.18 | 7.87 | 0.97 |
| **16**    |    **10.0** | **1218.5 rps** | **16.79** | **21.33** | **34.10** | **15.00** | **0.88** |
| 32        |        20.0 |  722.5 rps |  31.13 |  47.29 |  50.60 | 24.00 | 0.00 |
| 64        |        50.0 |  378.2 rps |  61.78 |  70.59 |  78.71 | 24.00 | 0.00 |

**10.8× throughput, and p99 *improved* to 0.16×.** Both at once, because at batch
size 1 the queue backs up under concurrency 24 and every request waits behind the
whole backlog.

**The curve has a peak, and the `fill rate` column explains why.** At batch 32 and 64
the fill rate is 0.00 — with only 24 concurrent clients those batches can *never*
fill, so `max_wait_ms` is paid in full on every single batch and buys nothing.
Throughput collapses from 1218 rps to 378.

The practical lesson: **max_batch_size above your concurrency is actively harmful.**
Tune it against real offered load, and watch fill rate, not just throughput.

## Architecture

```
  request
     │
     ▼
┌──────────────────┐
│ admission control│  at capacity? → 503 + Retry-After, immediately
└────────┬─────────┘
         ▼
┌──────────────────┐
│ circuit breaker  │  dependency failing? → 503, don't make it worse
└────────┬─────────┘
         ▼
┌──────────────────┐
│  dynamic batcher │  close batch on: size reached OR max_wait elapsed
│   ┌───┬───┬───┐  │
│   │ r │ r │ r │  │  queue full? → reject, don't queue the unservable
│   └───┴───┴───┘  │
└────────┬─────────┘
         ▼
    model.predict_batch([...])
         │
         ▼
  results fanned back to waiting callers, in order
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                                  # 54 tests
python benchmarks/batching_benchmark.py    # the table above
uvicorn serving.app:app --port 8000
```

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text":"this is great and wonderful"}'
# {"label":"positive","score":1.0,"tokens":5,"model":"sentiment-lexicon",
#  "version":"1.0.0","latency_ms":10.8,"queue_depth":0}

curl localhost:8000/metrics   # Prometheus exposition
curl localhost:8000/stats     # batcher, circuit, admission, histograms
```

Configuration is environment-driven: `MAX_BATCH_SIZE`, `MAX_WAIT_MS`,
`MAX_QUEUE_SIZE`, `MAX_CONCURRENT`, `MODEL_LATENCY_MS`.

## Design decisions

**Close a batch on size *or* deadline.** Waiting for N requests adds unbounded
latency when traffic is thin; never waiting gives up all throughput. Whichever comes
first is the whole rule, and `fill_rate` tells you which one is doing the work.

**Reject fast rather than queue deep.** A request accepted into a queue it cannot be
served from in time consumes memory and is then delivered late to a client that has
already given up. `QueueFull` → 503 with `Retry-After`.

**Shed load above a concurrency limit.** Serving more concurrent requests than the
hardware supports does not serve them faster — it serves all of them slower and
pushes every percentile past SLA simultaneously. Shedding keeps admitted requests fast.

**A failed batch fails all its requests.** This is a genuine property of batched
execution, not something to paper over. The error is reported as-is rather than
silently retried per-request.

**`/health` and `/ready` are separate.** A pod whose circuit has tripped is alive but
should be pulled from rotation, not restarted. Conflating them turns a dependency
blip into a restart loop.

**Interpolated percentiles.** Nearest-rank is the common shortcut and quantises badly:
with 20 observations, nearest-rank p99 equals the max, which makes a tail regression
invisible. A test pins this.

**Warmup before serving.** The first inference after load is often 10–100× slower —
lazy kernel compilation, allocator warmup. Without warmup that cost lands on a real
user, and it lands on the p99.

## The half-open state

Circuit breakers are usually implemented closed→open→closed, and that re-trips
immediately: full load returns to a dependency that has had no chance to recover.
This one admits exactly one probe in `HALF_OPEN`, requires `success_threshold`
consecutive successes to close, and reopens instantly on a failed probe.
`test_half_open_probe_then_close` and `test_failed_probe_reopens_immediately` pin
both halves.

## Project layout

```
src/serving/
├── batching.py     dynamic batcher, queue, admission rejection
├── metrics.py      histograms, interpolated percentiles, Prometheus output
├── reliability.py  circuit breaker (with half-open), admission controller
├── model.py        Model interface + deterministic CPU backends
└── app.py          FastAPI service, middleware, health/ready/metrics
```

## Known limitations

- The batcher is threaded, not async. For a CPU-bound Python model the GIL caps
  concurrency; the design assumes the batch function releases it (as a real
  inference runtime does).
- No continuous/iteration-level batching. For autoregressive generation, batches
  should admit new requests as sequences finish; here a batch runs to completion.
- Metrics live in-process, so percentiles are per-replica. Aggregating percentiles
  across replicas requires histogram buckets, not summaries — the current Prometheus
  output exposes summaries, which cannot be correctly averaged.
- The circuit breaker is per-process, so N replicas take N× the failures to protect a
  shared dependency.
- The benchmark's model cost is simulated with `sleep`, which models a GPU call that
  releases the GIL. A pure-Python CPU model would not show these numbers.

## License

MIT
