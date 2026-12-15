import time

import pytest

from serving import AdmissionController, CircuitBreaker, CircuitOpen, CircuitState


def test_starts_closed():
    assert CircuitBreaker().state is CircuitState.CLOSED


def test_trips_after_threshold():
    cb = CircuitBreaker(failure_threshold=3)
    for _ in range(3):
        cb.record_failure()
    assert cb.state is CircuitState.OPEN
    assert cb.trips == 1


def test_success_resets_consecutive_failures():
    cb = CircuitBreaker(failure_threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    cb.record_failure()
    assert cb.state is CircuitState.CLOSED


def test_open_circuit_fails_fast():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=10)
    cb.record_failure()
    with pytest.raises(CircuitOpen):
        cb.call(lambda: "never runs")


def test_half_open_probe_then_close():
    """The state people skip: probe before sending full load back."""
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05,
                        success_threshold=2)
    cb.record_failure()
    assert cb.state is CircuitState.OPEN
    time.sleep(0.06)
    assert cb.call(lambda: "ok") == "ok"      # probe admitted -> HALF_OPEN
    assert cb.state is CircuitState.HALF_OPEN
    cb.call(lambda: "ok")                      # second success closes it
    assert cb.state is CircuitState.CLOSED


def test_failed_probe_reopens_immediately():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05)
    cb.record_failure()
    time.sleep(0.06)
    with pytest.raises(ValueError):
        cb.call(lambda: (_ for _ in ()).throw(ValueError("still broken")))
    assert cb.state is CircuitState.OPEN
    assert cb.trips == 2


def test_call_passes_through_and_records():
    cb = CircuitBreaker()
    assert cb.call(lambda x: x * 2, 21) == 42
    assert cb.failure_rate == 0.0


def test_exception_propagates_after_recording():
    cb = CircuitBreaker(failure_threshold=10)
    with pytest.raises(KeyError):
        cb.call(lambda: (_ for _ in ()).throw(KeyError("k")))
    assert cb.failure_rate > 0


@pytest.mark.parametrize("bad", [dict(failure_threshold=0),
                                 dict(success_threshold=0),
                                 dict(recovery_timeout=0)])
def test_invalid_breaker_config(bad):
    with pytest.raises(ValueError):
        CircuitBreaker(**bad)


def test_admission_sheds_above_limit():
    ac = AdmissionController(max_concurrent=2)
    assert ac.try_acquire() and ac.try_acquire()
    assert not ac.try_acquire()
    assert ac.rejected == 1


def test_release_frees_capacity():
    ac = AdmissionController(max_concurrent=1)
    ac.try_acquire()
    ac.release()
    assert ac.try_acquire()


def test_release_never_goes_negative():
    ac = AdmissionController(max_concurrent=1)
    ac.release()
    ac.release()
    assert ac.in_flight == 0


def test_utilisation_and_snapshot():
    ac = AdmissionController(max_concurrent=4)
    ac.try_acquire()
    ac.try_acquire()
    assert ac.utilisation == 0.5
    assert ac.snapshot()["admitted"] == 2


def test_invalid_admission_config():
    with pytest.raises(ValueError):
        AdmissionController(max_concurrent=0)
