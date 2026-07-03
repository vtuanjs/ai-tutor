import pytest

from ai_tutor.gateway import CircuitBreaker, CircuitOpenError, CircuitState


def make_breaker(**kwargs) -> CircuitBreaker:
    defaults = {"name": "test", "failure_threshold": 3, "recovery_seconds": 0.05}
    return CircuitBreaker(**{**defaults, **kwargs})


async def test_starts_closed_and_allows_calls():
    breaker = make_breaker()
    await breaker.acquire()
    assert breaker.state is CircuitState.CLOSED


async def test_opens_after_threshold_failures():
    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()


async def test_success_resets_failure_count():
    breaker = make_breaker()
    await breaker.record_failure()
    await breaker.record_failure()
    await breaker.record_success()
    for _ in range(2):
        await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_after_recovery_then_closes_on_success():
    import asyncio

    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()  # probe allowed
    assert breaker.state is CircuitState.HALF_OPEN
    await breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_limits_concurrent_probes():
    import asyncio

    breaker = make_breaker(half_open_max_calls=1)
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()  # second probe rejected while first in flight


async def test_half_open_probe_failure_reopens():
    import asyncio

    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()
