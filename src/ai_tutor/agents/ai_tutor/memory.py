"""Conversation memory management (ai.md §6: short-term vs long-term memory,
summarization).

Rolling summary: once a chat thread grows past `keep_recent_turns`, older
messages are folded into a running summary via a single `SummaryModule`
call (LIGHT-tier, see `TaskType.MEMORY`), so long tutoring threads stop
growing the prompt linearly per turn. `TutorFlow.chat_reply` calls this
before building the prompt and persists the returned summary on
`TutorState.chat_summary` via the checkpointer.

Long-term memory (a per-student profile stored outside the thread) is a
separate, later concern — not implemented here.
"""

from typing import Any

from langchain_core.messages import BaseMessage

from ai_gateway import AIGateway
from ai_tutor.modules.base import ModuleConfig
from ai_tutor.modules.summary import DEFAULT_SUMMARY_PROMPT, SummaryInput, SummaryModule
from ai_tutor.settings import get_settings as get_tutor_settings
from ai_tutor.status import StatusStage, emit_status


def _format_message(message: Any) -> str:
    role = type(message).__name__.removesuffix("Message") or "Message"
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = str(content)
    return f"{role}: {content}"


async def condense_history(
    messages: list[Any],
    *,
    keep_recent_turns: int | None = None,
    existing_summary: str | None = None,
    gateway: AIGateway | None = None,
    model_chain: list[str] | None = None,
    temperature: float = 0.0,
    system_prompt: str = DEFAULT_SUMMARY_PROMPT,
    max_tokens: int | None = None,
    config: dict | None = None,
) -> tuple[str | None, list[BaseMessage]]:
    """Return (rolling summary, recent messages to keep verbatim).

    Below `keep_recent_turns` messages this is a no-op passthrough — no
    gateway call at all. Past it, everything older than the most recent
    `keep_recent_turns` is folded into `existing_summary` via one
    `SummaryModule` call. `keep_recent_turns=None` (the default) resolves to
    `TutorSettings.keep_recent_turns`.
    """
    if keep_recent_turns is None:
        keep_recent_turns = get_tutor_settings().keep_recent_turns
    if len(messages) <= keep_recent_turns:
        return existing_summary, list(messages)

    # Past the threshold a real (LIGHT-tier) LLM call folds older turns into
    # the summary — the slowest hidden step on a long thread, so give the UI
    # its own signal rather than letting it hide under "orchestrating".
    emit_status(StatusStage.SUMMARIZING)
    to_condense, recent = messages[:-keep_recent_turns], messages[-keep_recent_turns:]
    module = SummaryModule(
        ModuleConfig(
            model_chain=model_chain,
            temperature=temperature,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        ),
        gateway=gateway,
    )
    result = await module.run(
        SummaryInput(
            existing_summary=existing_summary,
            transcript="\n".join(_format_message(m) for m in to_condense),
        ),
        config=config,
    )
    return result.summary, list(recent)
