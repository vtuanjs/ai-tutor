"""Tracing / observability hooks for the gateway.

Every gateway call emits lifecycle events (start, per-model attempt, end)
carrying model id, latency, token usage, and estimated cost (see
`ai_gateway.pricing`) — pillar-1 metrics per ai.md §8. `chat()` populates
`input_tokens`/`output_tokens`/`cost_usd` from the provider's
`usage_metadata` on success (schema/tool calls or providers that don't
report usage leave them `None` rather than guessing); `stream()` populates
`ttft_ms` (time to first token) in addition to `latency_ms` (time to last
token / total call time), since only a streamed call has a meaningful gap
between the two.

Still planned: a real exporter backend. `NullTracer` (the default) drops
every event; a Langfuse exporter (the project's tracing backend — see
TutorFlow's @observe spans and the LangGraph callback handler in
ai_tutor.api.app) is the natural next backend. PII policy: traces must store
redacted text only (see ai_tutor.guardrails) once persistence exists.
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
    cost_usd: float | None = None
    ttft_ms: float | None = None  # time to first token; streaming calls only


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
