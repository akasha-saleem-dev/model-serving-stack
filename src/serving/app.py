"""FastAPI serving application."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .batching import DynamicBatcher, QueueFull
from .metrics import MetricsRegistry
from .model import SentimentModel
from .reliability import AdmissionController, CircuitBreaker, CircuitOpen

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger(__name__)

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = SentimentModel(latency_ms=float(os.getenv("MODEL_LATENCY_MS", "0")))
    warmup_ms = model.warmup()
    log.info("warmed up %s v%s in %.1f ms", model.name, model.version, warmup_ms)

    batcher = DynamicBatcher(
        model.predict_batch,
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "16")),
        max_wait_ms=float(os.getenv("MAX_WAIT_MS", "10")),
        max_queue_size=int(os.getenv("MAX_QUEUE_SIZE", "1000")),
    ).start()

    STATE.update(
        model=model,
        batcher=batcher,
        metrics=MetricsRegistry(),
        breaker=CircuitBreaker(failure_threshold=5, recovery_timeout=15.0),
        admission=AdmissionController(int(os.getenv("MAX_CONCURRENT", "64"))),
    )
    yield
    batcher.stop()
    STATE.clear()


app = FastAPI(title="model-serving-stack", version="0.3.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)


class PredictResponse(BaseModel):
    label: str
    score: float
    tokens: int
    model: str
    version: str
    latency_ms: float
    queue_depth: int


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    metrics: MetricsRegistry | None = STATE.get("metrics")
    if metrics is None:
        return await call_next(request)
    import time as _t
    start = _t.perf_counter()
    response = await call_next(request)
    elapsed = (_t.perf_counter() - start) * 1000
    metrics.observe("http_request_duration_ms", elapsed,
                    path=request.url.path, method=request.method)
    metrics.inc("http_requests_total", path=request.url.path,
                status=str(response.status_code))
    return response


@app.get("/health")
def health() -> dict:
    """Liveness: is the process up."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness: should this instance receive traffic.

    Distinct from /health on purpose. A pod whose circuit has tripped is alive
    but should be taken out of rotation, not restarted.
    """
    breaker: CircuitBreaker = STATE.get("breaker")
    admission: AdmissionController = STATE.get("admission")
    if breaker is None or admission is None:
        raise HTTPException(503, "not initialised")
    healthy = breaker.state.value != "open" and admission.utilisation < 0.95
    if not healthy:
        raise HTTPException(503, {"circuit": breaker.snapshot(),
                                  "admission": admission.snapshot()})
    return {"status": "ready", "circuit": breaker.snapshot(),
            "admission": admission.snapshot()}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics_endpoint() -> str:
    m: MetricsRegistry = STATE.get("metrics")
    if m is None:
        raise HTTPException(503, "not initialised")
    batcher: DynamicBatcher = STATE["batcher"]
    for key, value in batcher.stats.as_dict().items():
        m.gauge(f"batcher_{key}", value)
    m.gauge("queue_depth", batcher.queue.qsize())
    return m.prometheus()


@app.get("/stats")
def stats() -> dict:
    return {
        "model": {"name": STATE["model"].name, "version": STATE["model"].version,
                  "batch_calls": STATE["model"].calls},
        "batcher": STATE["batcher"].stats.as_dict(),
        "queue_depth": STATE["batcher"].queue.qsize(),
        "circuit": STATE["breaker"].snapshot(),
        "admission": STATE["admission"].snapshot(),
        "metrics": STATE["metrics"].snapshot(),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    import time as _t

    admission: AdmissionController = STATE["admission"]
    breaker: CircuitBreaker = STATE["breaker"]
    batcher: DynamicBatcher = STATE["batcher"]
    metrics: MetricsRegistry = STATE["metrics"]

    if not admission.try_acquire():
        metrics.inc("requests_shed_total")
        raise HTTPException(
            503, "server at capacity; shedding load to protect admitted requests",
            headers={"Retry-After": "1"},
        )

    start = _t.perf_counter()
    try:
        result = breaker.call(batcher.submit, req.text, timeout=30.0)
    except CircuitOpen as exc:
        metrics.inc("circuit_rejections_total")
        raise HTTPException(503, str(exc), headers={"Retry-After": "15"}) from exc
    except QueueFull as exc:
        metrics.inc("queue_full_total")
        raise HTTPException(503, str(exc), headers={"Retry-After": "1"}) from exc
    except TimeoutError as exc:
        metrics.inc("timeouts_total")
        raise HTTPException(504, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        metrics.inc("inference_errors_total")
        raise HTTPException(500, f"inference failed: {exc}") from exc
    finally:
        admission.release()

    latency = (_t.perf_counter() - start) * 1000
    metrics.observe("inference_duration_ms", latency)
    metrics.inc("predictions_total", label=result["label"])

    return PredictResponse(
        **result, model=STATE["model"].name, version=STATE["model"].version,
        latency_ms=round(latency, 3), queue_depth=batcher.queue.qsize(),
    )
