"""Async-safe circuit breaker.

State machine:

    CLOSED --(failures >= threshold)--> OPEN
    OPEN --(recovery timeout elapsed)--> HALF_OPEN
    HALF_OPEN --(probe succeeds)--> CLOSED
    HALF_OPEN --(probe fails)--> OPEN

While OPEN, calls fail fast with CircuitOpenError instead of hitting a
provider that is known to be down — protecting latency budgets and avoiding
retry storms against an already-degraded dependency.
"""

import asyncio
import enum
import time
from dataclasses import dataclass, field

from ai_tutor.gateway.errors import GatewayError


class CircuitState(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(GatewayError):
    def __init__(self, name: str, retry_after: float):
        self.name = name
        self.retry_after = retry_after
        super().__init__(f"Circuit '{name}' is open; retry in {retry_after:.1f}s")


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _half_open_in_flight: int = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def state(self) -> CircuitState:
        return self._state

    async def acquire(self) -> None:
        """Check whether a call may proceed. Raises CircuitOpenError if not."""
        async with self._lock:
            if self._state is CircuitState.OPEN:
                elapsed = time.monotonic() - self._opened_at
                if elapsed < self.recovery_seconds:
                    raise CircuitOpenError(self.name, self.recovery_seconds - elapsed)
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0

            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitOpenError(self.name, self.recovery_seconds)
                self._half_open_in_flight += 1

    async def record_success(self) -> None:
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._state = CircuitState.CLOSED
            self._failure_count = 0

    async def record_failure(self) -> None:
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                # The probe failed: reopen immediately and restart the recovery clock.
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._trip()
                return
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._trip()

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = time.monotonic()
        self._failure_count = 0
