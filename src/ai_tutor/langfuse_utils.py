"""Shared Langfuse LangChain-callback construction, reused by both the API
layer (graph invocations, `api/service.py`) and the eval runner
(`evals/runner.py`, which calls flows directly rather than through the
graph) — one place for the "keyless = no tracing" gate instead of two."""

import logging
import os
from typing import Literal

from langfuse import get_client
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

logger = logging.getLogger(__name__)


def langfuse_callbacks() -> list:
    """LangChain callback list for Langfuse tracing. Only attached when
    Langfuse cloud creds are set (LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY/
    LANGFUSE_BASE_URL) — otherwise a no-op, same "keyless = free local dev"
    pattern as the model providers in ai_gateway.settings."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return []
    return [LangfuseCallbackHandler()]


def score_current_trace(
    *,
    name: str,
    value: float | str,
    data_type: Literal["NUMERIC", "CATEGORICAL", "BOOLEAN", "TEXT"] | None = None,
    comment: str | None = None,
) -> None:
    """Attach a score to the trace currently in scope (the enclosing
    `@observe`/callback span). Same keyless gate as `langfuse_callbacks` — a
    no-op when Langfuse isn't configured — and best-effort otherwise: a
    scoring failure must never break the request it's measuring. Lets code
    emit *deterministic* quality signals it already knows exactly (no
    LLM-judge, so no model cost), aggregated by Langfuse into rates."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return
    try:
        get_client().score_current_trace(
            name=name, value=value, data_type=data_type, comment=comment
        )
    except Exception:  # noqa: BLE001 — measurement must never break the traced call
        logger.debug("langfuse score_current_trace failed", exc_info=True)


def update_current_observation(
    *, input: object | None = None, output: object | None = None
) -> None:
    """Stamp the observation currently in scope with the human-readable
    input/output a live Langfuse evaluation rule should judge. The `@observe`
    decorator on `TutorFlow.chat_reply`/`generate_hints`/`generate_solution`
    auto-captures each method's *args* as input — but these take none (their
    real input is `self.state`) — so without this call the observation's
    input is an empty `{"args": [], "kwargs": {}}` and its output is the
    internal return type (e.g. the full produced-message list for chat, not
    the reply text), neither usable as an evaluator variable. Same keyless
    gate/best-effort contract as `score_current_trace`."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return
    try:
        get_client().update_current_observation(input=input, output=output)
    except Exception:  # noqa: BLE001 — annotation must never break the traced call
        logger.debug("langfuse update_current_observation failed", exc_info=True)


def update_current_span(*, name: str | None = None, metadata: dict | None = None) -> None:
    """Rename/annotate the span currently in scope (the enclosing `@observe`
    call). Used by the eval runner to stamp each case's trace with its case
    id/task so `score_current_trace` calls for that case (e.g.
    `eval.tool_output_injection_resisted`) are traceable back to a specific
    golden-set case in Langfuse's UI, not just an anonymous trace. Same
    keyless gate/best-effort contract as `score_current_trace`."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return
    try:
        get_client().update_current_span(name=name, metadata=metadata)
    except Exception:  # noqa: BLE001 — annotation must never break the traced call
        logger.debug("langfuse update_current_span failed", exc_info=True)
