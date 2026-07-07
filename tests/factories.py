"""Shared test-data builders, so the DB-backed tests don't each re-spell the
same boilerplate row."""

from storages import ToolEscalation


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
