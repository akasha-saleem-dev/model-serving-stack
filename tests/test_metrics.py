import pytest

from serving import Histogram, MetricsRegistry, percentile


def test_percentile_interpolates():
    vals = list(range(1, 101))  # 1..100
    assert percentile(vals, 0.5) == pytest.approx(50.5)
    assert percentile(vals, 0.99) == pytest.approx(99.01, abs=0.1)


def test_percentile_edges():
    vals = [5.0, 1.0, 3.0]
    assert percentile(vals, 0.0) == 1.0
    assert percentile(vals, 1.0) == 5.0


def test_percentile_single_and_empty():
    assert percentile([7.0], 0.99) == 7.0
    assert percentile([], 0.5) == 0.0


def test_percentile_rejects_bad_p():
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


def test_interpolation_beats_nearest_rank_on_small_samples():
    """With 20 samples, nearest-rank p99 == max, hiding tail regressions."""
    vals = list(range(20))
    assert percentile(vals, 0.99) != max(vals)


def test_histogram_snapshot():
    h = Histogram(name="t")
    for v in range(1, 101):
        h.observe(float(v))
    snap = h.snapshot()
    assert snap["count"] == 100
    assert snap["min"] == 1.0 and snap["max"] == 100.0
    assert snap["p50"] < snap["p95"] < snap["p99"]


def test_histogram_window_is_bounded():
    h = Histogram(name="t", window=10)
    for v in range(100):
        h.observe(float(v))
    assert len(h.values) == 10
    assert h.count == 100  # total count survives even though the window rolls


def test_empty_histogram_snapshot_is_zeros():
    assert Histogram(name="t").snapshot()["count"] == 0


def test_counters_and_gauges():
    m = MetricsRegistry()
    m.inc("requests")
    m.inc("requests", 4)
    m.gauge("queue_depth", 7)
    snap = m.snapshot()
    assert snap["counters"]["requests"] == 5
    assert snap["gauges"]["queue_depth"] == 7


def test_labels_separate_series():
    m = MetricsRegistry()
    m.inc("http", status="200")
    m.inc("http", status="500")
    m.inc("http", status="200")
    c = m.snapshot()["counters"]
    assert c['http{status="200"}'] == 2
    assert c['http{status="500"}'] == 1


def test_timer_records_even_when_block_raises():
    m = MetricsRegistry()
    with pytest.raises(ValueError):
        with m.timer("op"):
            raise ValueError("boom")
    assert m.snapshot()["histograms"]["op"]["count"] == 1


def test_prometheus_exposition_shape():
    m = MetricsRegistry()
    m.inc("requests_total", 3)
    m.gauge("queue_depth", 2)
    m.observe("latency_ms", 10.0)
    m.observe("latency_ms", 20.0)
    out = m.prometheus()
    assert "# TYPE requests_total counter" in out
    assert "# TYPE queue_depth gauge" in out
    assert 'latency_ms{quantile="0.5"}' in out
    assert "latency_ms_count" in out


def test_reset_clears():
    m = MetricsRegistry()
    m.inc("x")
    m.reset()
    assert m.snapshot()["counters"] == {}
