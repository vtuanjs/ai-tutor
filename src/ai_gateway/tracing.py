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

`LoggingTracer` is the first real backend: one JSON line per lifecycle event
on a dedicated `ai_gateway.tracing` logger, so `get_gateway()` events are
queryable in `logs/app.log` today (see ai_tutor.api.app's handler setup) with
no import back into `ai_tutor` — the logger just inherits whatever
handlers/formatters/context filters (request/thread/user id) the host app
already attached to the root logger. `event.error` is redacted with
`pkg.utils.redact_pii` (the same pattern set `ai_gateway.guardrails.PIIRedactor`
uses) before it's logged, in case a provider ever echoes part of the input
back in an error message — CallEvent otherwise carries no raw prompt/reply
text.

A cache hit (`ai_gateway.gateway.AIGateway.chat`'s early-return branch, see
`ai_gateway.cache`) short-circuits *before* the fallback loop, so it never
emits a `CallEvent` and is invisible to both `LoggingTracer` and the
LangChain-level auto-instrumentation (TutorFlow's `@observe` spans / the
LangGraph `CallbackHandler` in ai_tutor.api.app only see an actual
`client.ainvoke`, which a cache hit never makes). `GatewayTracer.on_cache_hit`
is the dedicated hook for that case, logged by `LoggingTracer` like any other
event — grep `logs/app.log` for `"event": "cache_hit"`. Not reported to
Langfuse: a cache hit isn't a model attempt Langfuse's own instrumentation
would otherwise show, and duplicating that signal into a second tracing
backend wasn't worth the added surface for what the structured logs already
cover.
"""

import json
import logging
from dataclasses import dataclass
from typing import Protocol

from pkg.utils import redact_pii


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

    def on_call_start(self, model_chain: list[str], *, prompt_chars: int | None = None) -> None: ...

    def on_attempt(self, event: CallEvent) -> None: ...

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None: ...

    def on_cache_hit(self, model_chain: list[str]) -> None: ...


class NullTracer:
    """No-op tracer: drops every event. Still the default `AIGateway()`
    constructor arg (e.g. for tests); `get_gateway()` wires `LoggingTracer`
    instead so the app's real gateway calls are actually observable."""

    def on_call_start(self, model_chain: list[str], *, prompt_chars: int | None = None) -> None:
        return None

    def on_attempt(self, event: CallEvent) -> None:
        return None

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        return None

    def on_cache_hit(self, model_chain: list[str]) -> None:
        return None


_tracing_logger = logging.getLogger("ai_gateway.tracing")


class LoggingTracer:
    """Structured-log exporter: one JSON line per lifecycle event, logged
    through the standard `logging` module so it picks up whatever handlers
    the host app configured (console/file, request-id filter, level) without
    `ai_gateway` depending on `ai_tutor`'s app wiring at all."""

    def on_call_start(self, model_chain: list[str], *, prompt_chars: int | None = None) -> None:
        _tracing_logger.info(
            json.dumps(
                {"event": "call_start", "model_chain": model_chain, "prompt_chars": prompt_chars}
            )
        )

    def on_attempt(self, event: CallEvent) -> None:
        error = redact_pii(event.error)[0] if event.error else None
        payload = {
            "event": "attempt",
            "model_id": event.model_id,
            "provider": event.provider,
            "outcome": event.outcome,
            "latency_ms": event.latency_ms,
            "input_tokens": event.input_tokens,
            "output_tokens": event.output_tokens,
            "cost_usd": event.cost_usd,
            "ttft_ms": event.ttft_ms,
            "error": error,
        }
        level = logging.INFO if event.outcome == "success" else logging.WARNING
        _tracing_logger.log(level, json.dumps(payload))

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        level = logging.INFO if succeeded else logging.WARNING
        _tracing_logger.log(
            level, json.dumps({"event": "call_end", "succeeded": succeeded, "attempts": attempts})
        )

    def on_cache_hit(self, model_chain: list[str]) -> None:
        _tracing_logger.info(json.dumps({"event": "cache_hit", "model_chain": model_chain}))
