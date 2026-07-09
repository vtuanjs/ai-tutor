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
event — grep `logs/app.log` for `"event": "cache_hit"` — and, unlike the
Langfuse-only tracer this replaced, also given its own `OtelTracer` span
(`cache_hit`), since a cache hit is real information worth seeing in the
`/admin` waterfall even though it isn't a model attempt.
"""

import json
import logging
from dataclasses import dataclass
from typing import Protocol

from opentelemetry import trace as otel_trace

from pkg.utils import redact_pii

logger = logging.getLogger(__name__)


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


# Attribute key carrying a span's `storages.postgres.models.SpanKind` value
# (a plain string, e.g. "MODEL_ATTEMPT"/"CACHE_HIT") — the one piece of the
# Postgres-exporter contract `ai_gateway` needs to know about. It's a bare
# string constant, not an import of the enum itself (that lives in
# `ai_tutor`/`storages`, off limits here); `ai_tutor.observability.otel`
# imports this constant and parses the value back into `SpanKind`.
SPAN_KIND_ATTR = "span.kind"
_MODEL_ATTEMPT_KIND = "MODEL_ATTEMPT"
_CACHE_HIT_KIND = "CACHE_HIT"

# Score name the Postgres exporter (`ai_tutor.observability.otel`) derives
# from a `MODEL_ATTEMPT` span's `cost_usd` attribute — kept here (rather
# than inline in the exporter) since it's the shared name both sides of that
# split (`ai_gateway`'s span attribute, `ai_tutor`'s score row) must agree on.
_COST_SCORE = "cost_usd"


class OtelTracer:
    """Emits each attempt/cache-hit as an OpenTelemetry span via the plain
    OTel API — replaces `LangfuseCostTracer` (ADR 0008). Takes an optional
    `tracer` (DI, same shape as `AIGateway(cache=..., tracer=...)` itself —
    `.claude/rules/architecture.md`); defaults to
    `opentelemetry.trace.get_tracer(...)`, which returns a proxy that
    forwards to whatever `TracerProvider` is registered globally
    (`ai_tutor.observability.otel.configure()` sets it at startup). Either
    way this class needs no reference to `ai_tutor` at all, and is a safe
    no-op when tracing isn't configured — the ambient default tracer drops
    every span. A span carries `cost_usd` as a plain attribute rather than
    emitting a score directly (`ai_gateway` cannot call
    `ai_tutor.observability.otel.score_current_trace` — that would violate
    the no-`ai_tutor`-imports rule); the Postgres exporter derives the
    `cost_usd` `TraceScore` from a `MODEL_ATTEMPT` span's attribute instead,
    the same "compute it once, for free" value `LangfuseCostTracer` used to
    score directly."""

    def __init__(self, tracer: otel_trace.Tracer | None = None):
        self._tracer = tracer or otel_trace.get_tracer("ai_gateway.tracing")

    def on_call_start(self, model_chain: list[str], *, prompt_chars: int | None = None) -> None:
        return None

    def on_attempt(self, event: CallEvent) -> None:
        try:
            error = redact_pii(event.error)[0] if event.error else None
            attributes = {
                SPAN_KIND_ATTR: _MODEL_ATTEMPT_KIND,
                "model_id": event.model_id,
                "provider": event.provider,
                "outcome": event.outcome,
                **({"latency_ms": event.latency_ms} if event.latency_ms is not None else {}),
                **({"input_tokens": event.input_tokens} if event.input_tokens is not None else {}),
                **(
                    {"output_tokens": event.output_tokens}
                    if event.output_tokens is not None
                    else {}
                ),
                **({"cost_usd": event.cost_usd} if event.cost_usd is not None else {}),
                **({"ttft_ms": event.ttft_ms} if event.ttft_ms is not None else {}),
                **({"error": error} if error else {}),
            }
            span = self._tracer.start_span("model_attempt", attributes=attributes)
            span.end()
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel model_attempt span failed", exc_info=True)

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        return None

    def on_cache_hit(self, model_chain: list[str]) -> None:
        try:
            span = self._tracer.start_span(
                "cache_hit", attributes={SPAN_KIND_ATTR: _CACHE_HIT_KIND}
            )
            span.end()
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel cache_hit span failed", exc_info=True)


class CompositeTracer:
    """Fans one lifecycle event out to several `GatewayTracer`s. Lets
    `get_gateway()` combine `LoggingTracer` (structured logs, always on)
    with `OtelTracer` (OTel spans, keyless no-op) without either
    backend knowing about the other. A sub-tracer raising never breaks the
    call path or the remaining sub-tracers — each is isolated individually,
    on top of each backend's own internal best-effort contract."""

    def __init__(self, tracers: list[GatewayTracer]):
        self._tracers = tracers

    def _fan_out(self, method: str, *args: object, **kwargs: object) -> None:
        for tracer in self._tracers:
            try:
                getattr(tracer, method)(*args, **kwargs)
            except Exception:  # noqa: BLE001 — a tracer must never break the traced call
                logger.debug("tracer %r.%s failed", tracer, method, exc_info=True)

    def on_call_start(self, model_chain: list[str], *, prompt_chars: int | None = None) -> None:
        self._fan_out("on_call_start", model_chain, prompt_chars=prompt_chars)

    def on_attempt(self, event: CallEvent) -> None:
        self._fan_out("on_attempt", event)

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        self._fan_out("on_call_end", succeeded=succeeded, attempts=attempts)

    def on_cache_hit(self, model_chain: list[str]) -> None:
        self._fan_out("on_cache_hit", model_chain)
