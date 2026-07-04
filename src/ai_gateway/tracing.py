"""Tracing / observability hooks for the gateway — STRUCTURE ONLY.

Planned (ai.md §8: tracing, dashboards & alerting):
- Every gateway call emits lifecycle events (start, success, failure,
  fallback, circuit-open) with model id, latency, token usage, and error
  class — enough to answer "which provider is slow/failing and what did it
  cost" without reading logs.
- Backends: start with structured logging, then a Langfuse exporter (the
  project's tracing backend — see TutorFlow's @observe spans and the
  LangGraph callback handler in ai_tutor.api.app). PII policy: traces store
  redacted text only (see ai_tutor.guardrails).

Integration point: `AIGateway` will take a `GatewayTracer` (default
`NullTracer`) and call these hooks inside `chat()`/`stream()` around the
fallback loop — the same places it already calls the circuit breaker.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class CallEvent:
    """One model attempt inside a gateway call."""

    model_id: str
    provider: str
    outcome: str  # "success" | "failure" | "skipped_circuit_open"
    latency_ms: float | None = None
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class GatewayTracer(Protocol):
    """Contract for trace backends. Hooks must never raise into the call path."""

    def on_call_start(self, model_chain: list[str]) -> None: ...

    def on_attempt(self, event: CallEvent) -> None: ...

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None: ...


class NullTracer:
    """No-op tracer: the default until a real backend lands."""

    def on_call_start(self, model_chain: list[str]) -> None:
        return None

    def on_attempt(self, event: CallEvent) -> None:
        return None

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        return None
