import threading
import time

import pytest

from serving import DynamicBatcher, QueueFull, SentimentModel


def identity_batch(payloads):
    return list(payloads)


def test_single_request_round_trips():
    with DynamicBatcher(identity_batch, max_wait_ms=5) as b:
        assert b.submit("hello") == "hello"


def test_concurrent_requests_are_batched():
    """The whole point: concurrent submits should share a batch."""
    seen_sizes = []

    def batch_fn(payloads):
        seen_sizes.append(len(payloads))
        return list(payloads)

    with DynamicBatcher(batch_fn, max_batch_size=8, max_wait_ms=50) as b:
        results = [None] * 8
        threads = [
            threading.Thread(target=lambda i=i: results.__setitem__(i, b.submit(i)))
            for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert sorted(results) == list(range(8))
    assert max(seen_sizes) > 1, f"no batching occurred: {seen_sizes}"


def test_batch_closes_on_timeout_when_traffic_is_thin():
    with DynamicBatcher(identity_batch, max_batch_size=64, max_wait_ms=10) as b:
        b.submit("only one")
        assert b.stats.timeout_batches >= 1
        assert b.stats.full_batches == 0


def test_batch_closes_on_size_when_traffic_is_heavy():
    with DynamicBatcher(identity_batch, max_batch_size=4, max_wait_ms=500) as b:
        threads = [threading.Thread(target=lambda i=i: b.submit(i)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert b.stats.full_batches >= 1


def test_results_map_to_the_right_requests():
    """Ordering is the one thing a batcher must never get wrong."""
    with DynamicBatcher(lambda ps: [p * 10 for p in ps],
                        max_batch_size=16, max_wait_ms=30) as b:
        results = {}
        threads = [
            threading.Thread(target=lambda i=i: results.__setitem__(i, b.submit(i)))
            for i in range(16)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert results == {i: i * 10 for i in range(16)}


def test_batch_function_failure_fails_every_request_in_the_batch():
    def boom(payloads):
        raise ValueError("kernel panic")

    with DynamicBatcher(boom, max_wait_ms=5) as b:
        with pytest.raises(RuntimeError, match="kernel panic"):
            b.submit("x")


def test_wrong_result_count_is_detected():
    with DynamicBatcher(lambda ps: ps[:-1] if len(ps) > 1 else [], max_wait_ms=5) as b:
        with pytest.raises(RuntimeError, match="results for"):
            b.submit("x")


def test_queue_full_rejects_rather_than_blocking():
    def slow(payloads):
        time.sleep(0.5)
        return list(payloads)

    with DynamicBatcher(slow, max_batch_size=1, max_wait_ms=1,
                        max_queue_size=2) as b:
        for _ in range(3):
            try:
                b.submit_async("x")
            except QueueFull:
                break
        else:
            pytest.fail("expected QueueFull")
        assert b.stats.rejected >= 1


def test_submit_timeout_raises():
    def never(payloads):
        time.sleep(5)
        return list(payloads)

    with DynamicBatcher(never, max_wait_ms=1) as b:
        with pytest.raises(TimeoutError):
            b.submit("x", timeout=0.2)


@pytest.mark.parametrize("bad", [dict(max_batch_size=0), dict(max_wait_ms=-1),
                                 dict(max_queue_size=0)])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        DynamicBatcher(identity_batch, **bad)


def test_double_start_raises():
    b = DynamicBatcher(identity_batch)
    b.start()
    try:
        with pytest.raises(RuntimeError, match="already started"):
            b.start()
    finally:
        b.stop()


def test_stats_report_fill_rate():
    with DynamicBatcher(identity_batch, max_batch_size=2, max_wait_ms=5) as b:
        b.submit("a")
        d = b.stats.as_dict()
        assert d["requests"] == 1
        assert 0.0 <= d["fill_rate"] <= 1.0


def test_real_model_through_batcher():
    model = SentimentModel()
    with DynamicBatcher(model.predict_batch, max_batch_size=4, max_wait_ms=10) as b:
        assert b.submit("this is great and wonderful")["label"] == "positive"
        assert b.submit("this is terrible and awful")["label"] == "negative"
