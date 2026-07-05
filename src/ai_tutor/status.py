"""Best-effort progress events for the chat UI's live status line.

Uses LangGraph's custom stream channel (`get_stream_writer`) so a running
flow or tool can report what it's doing (orchestrating, delegating to a
sub-agent, calling a tool, answering) without coupling to how — or whether
— the caller consumes it. Lives at the package root, not under `agents/`,
so both the flow layer and the tools layer can import it without crossing
the flows -> tools import direction. `get_stream_writer` raises outside a
graph run (e.g. plain unit tests calling `TutorFlow`/`ToolGroupAgent`
directly), so `emit_status` swallows that and becomes a no-op there. It
also raises a plain `KeyError` when called inside a Runnable's config
context that isn't a full Pregel graph run (e.g. a `BaseTool.ainvoke()`
called directly in a test, outside any graph) — that case is a no-op too.
"""

from langgraph.config import get_stream_writer


def emit_status(status: str, **fields: str) -> None:
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        return
    writer({"status": status, **fields})
