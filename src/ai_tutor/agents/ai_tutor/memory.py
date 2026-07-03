"""Conversation memory management — STRUCTURE ONLY, not implemented yet.

Planned (ai.md §6: short-term vs long-term memory, summarization):
- Rolling summary: past `keep_recent_turns`, older chat history is
  compressed into a running summary (a LIGHT-tier LLM call — built as a
  normal `BaseModule`), so long tutoring threads stop growing the prompt
  linearly per turn.
- Long-term memory (later): per-student profile — topics struggled with,
  preferred explanation style — stored outside the thread and injected as
  context.

Integration point: `TutorFlow.chat_reply` will call `condense_history`
on `state.messages` before building the prompt; the summary persists on
`TutorState` via the checkpointer.
"""

from typing import Any

from langchain_core.messages import BaseMessage


async def condense_history(
    messages: list[Any],
    *,
    keep_recent_turns: int = 10,
    existing_summary: str | None = None,
) -> tuple[str | None, list[BaseMessage]]:
    """Return (rolling summary, recent messages to keep verbatim).

    Not implemented yet — currently a passthrough: returns the existing
    summary and the full message list unchanged, so it can be called from
    `chat_reply` today with zero behavior change.
    """
    # TODO(memory): summarize messages older than keep_recent_turns via a
    # LIGHT-tier module call, folding into existing_summary.
    return existing_summary, list(messages)
