"""Shared test-data builders, so the DB-backed tests don't each re-spell the
same boilerplate row."""

from storages import (
    ScoreType,
    SpanKind,
    ToolEscalation,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
)


def make_tool_escalation(**overrides) -> ToolEscalation:
    """A `ToolEscalation` with sensible defaults; pass keyword overrides for
    the fields a given test cares about (e.g. `status=`, `question=`)."""
    fields = {
        "tool_domain": "escalation",
        "question": "q",
        "model_chain": [],
        "thinking_budget_tokens": 0,
        "reply_schema": "EscalationOutput",
        "reply_payload": {"final_answer": "42"},
    }
    fields.update(overrides)
    return ToolEscalation(**fields)


def make_trace_session(**overrides) -> TraceSession:
    fields = {"kind": TraceSessionKind.CHAT}
    fields.update(overrides)
    return TraceSession(**fields)


def make_trace_span(*, session_id: str, **overrides) -> TraceSpan:
    fields = {"session_id": session_id, "name": "flow_method", "kind": SpanKind.FLOW_METHOD}
    fields.update(overrides)
    return TraceSpan(**fields)


def make_trace_score(*, session_id: str, **overrides) -> TraceScore:
    fields = {
        "session_id": session_id,
        "name": "cost_usd",
        "data_type": ScoreType.NUMERIC,
        "value_num": 0.01,
    }
    fields.update(overrides)
    return TraceScore(**fields)
