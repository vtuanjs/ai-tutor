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
from ai_gateway.models import estimate_tokens
from modules.base import ModuleConfig
from modules.summary import DEFAULT_SUMMARY_PROMPT, SummaryInput, SummaryModule
from observability.otel import observe
from settings import get_settings as get_tutor_settings
from status import StatusStage, emit_status
from storages.postgres.models import SpanKind


def _format_message(message: Any) -> str:
    role = type(message).__name__.removesuffix("Message") or "Message"
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = str(content)
    return f"{role}: {content}"


def _recent_tokens(messages: list[Any]) -> int:
    return estimate_tokens(sum(len(_format_message(m)) for m in messages))


@observe(name="condense_history", kind=SpanKind.SUMMARY)
async def condense_history(
    messages: list[Any],
    *,
    keep_recent_turns: int | None = None,
    recent_history_token_budget: int | None = None,
    existing_summary: str | None = None,
    gateway: AIGateway | None = None,
    model_chain: list[str] | None = None,
    temperature: float = 0.0,
    system_prompt: str = DEFAULT_SUMMARY_PROMPT,
    max_tokens: int | None = None,
    config: dict | None = None,
) -> tuple[str | None, list[BaseMessage]]:
    """Return (rolling summary, recent messages to keep verbatim).

    Two independent caps on the verbatim "recent" window, either of which can
    trigger a fold: `keep_recent_turns` bounds turn *count*; separately,
    `recent_history_token_budget` bounds turn *size* (estimated tokens), so a
    handful of unusually long messages (a big pasted problem set, a huge tool
    result) can't stay verbatim just because they're under the count
    threshold — history growing unboundedly per turn isn't only a
    how-many-messages problem. Below both caps this is a no-op passthrough —
    no gateway call at all. Past either, everything older than the resulting
    "recent" window is folded into `existing_summary` via one `SummaryModule`
    call. `None` (the default for both caps) resolves to the matching
    `TutorSettings` field.
    """
    if keep_recent_turns is None:
        keep_recent_turns = get_tutor_settings().keep_recent_turns
    if recent_history_token_budget is None:
        recent_history_token_budget = get_tutor_settings().recent_history_token_budget

    if keep_recent_turns <= 0:
        to_condense, recent = list(messages), []
    else:
        to_condense, recent = messages[:-keep_recent_turns], messages[-keep_recent_turns:]
    # Shrink `recent` from the front until it fits the token budget (or only
    # one message is left — a single message is never split, whatever its
    # size, since condensing it away would just lose it with nothing to fold
    # a partial version into).
    while len(recent) > 1 and _recent_tokens(recent) > recent_history_token_budget:
        to_condense.append(recent.pop(0))

    if not to_condense:
        return existing_summary, list(recent)

    # Past the threshold a real (LIGHT-tier) LLM call folds older turns into
    # the summary — the slowest hidden step on a long thread, so give the UI
    # its own signal rather than letting it hide under "routing".
    emit_status(StatusStage.SUMMARIZING)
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
