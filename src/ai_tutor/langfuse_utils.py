"""Shared Langfuse LangChain-callback construction, reused by both the API
layer (graph invocations, `api/service.py`) and the eval runner
(`evals/runner.py`, which calls flows directly rather than through the
graph) — one place for the "keyless = no tracing" gate instead of two."""

import os

from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler


def langfuse_callbacks() -> list:
    """LangChain callback list for Langfuse tracing. Only attached when
    Langfuse cloud creds are set (LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY/
    LANGFUSE_BASE_URL) — otherwise a no-op, same "keyless = free local dev"
    pattern as the model providers in ai_gateway.settings."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return []
    return [LangfuseCallbackHandler()]
