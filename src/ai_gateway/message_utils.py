"""Pure helpers that inspect or transform a message list before it reaches a
provider client — no provider SDK calls, no gateway state."""

from typing import Any, Sequence

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage

from ai_gateway.providers import Provider
from pkg.utils import wrap_untrusted_data


def messages_have_image(messages: Sequence[BaseMessage] | str) -> bool:
    """True if any message's content is a multimodal block list containing
    an image part — the same implicit-trigger style as `tools=` already
    uses to narrow the chain, so callers don't need a separate flag."""
    if isinstance(messages, str):
        return False
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("image_url", "image"):
                return True
    return False


def prompt_chars(messages: Sequence[BaseMessage] | str) -> int:
    """Total character length of a message list's content — a cheap,
    provider-independent proxy for prompt size, logged per call so growth
    (e.g. an unbounded chat history) is visible before it becomes a token
    budget problem. Multimodal blocks contribute their text parts only; a
    prompt-injection or image block isn't budget-relevant character volume."""
    if isinstance(messages, str):
        return len(messages)
    total = 0
    for message in messages:
        content = getattr(message, "content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    total += len(block["text"])
    return total


def usage_from_result(result: Any) -> tuple[int | None, int | None]:
    """(input_tokens, output_tokens) from an AIMessage's `usage_metadata`, or
    (None, None) for schema/tool results (a BaseModel, not an AIMessage) or
    providers that don't report usage."""
    usage = getattr(result, "usage_metadata", None)
    if not usage:
        return None, None
    return usage.get("input_tokens"), usage.get("output_tokens")


def wrap_tool_outputs(messages: Sequence[BaseMessage] | str) -> Sequence[BaseMessage] | str:
    """Delimit every `ToolMessage`'s content as untrusted data before it
    reaches a provider — defense-in-depth against indirect prompt injection
    (a tool result that echoes back text containing an override phrase).
    Applied here, the single choke point every call passes through, rather
    than at each `ToolMessage`-constructing call site, so callers that reuse
    a tool observation's raw `content` for other purposes (e.g. relaying an
    escalation result verbatim to the user) are unaffected — only the copy
    sent to the provider is wrapped. Returns a new list; never mutates the
    caller's messages, for the same reason `apply_prompt_caching` doesn't."""
    if isinstance(messages, str):
        return messages
    result = list(messages)
    for i, message in enumerate(result):
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            result[i] = ToolMessage(
                content=wrap_untrusted_data(message.content),
                tool_call_id=message.tool_call_id,
                name=message.name,
            )
    return result


def apply_prompt_caching(
    messages: Sequence[BaseMessage] | str, provider_enum: Provider | None
) -> Sequence[BaseMessage] | str:
    """Mark the static system-prompt prefix cacheable for providers with
    explicit prompt caching (Anthropic today; a silent no-op elsewhere).

    Every caller builds messages with the system prompt first and dynamic
    content (history, the newest user turn) after — see
    `.claude/rules/architecture.md`'s flow/module layering — so the first
    `SystemMessage` is the one block guaranteed byte-identical across repeat
    calls, and the only one this marks. Returns a new list; never mutates
    the caller's messages, since the same object is reused across fallback
    attempts to other providers.
    """
    if provider_enum != Provider.ANTHROPIC or isinstance(messages, str):
        return messages
    result = list(messages)
    for i, message in enumerate(result):
        if not isinstance(message, SystemMessage):
            continue
        content = message.content
        if isinstance(content, str):
            blocks: list[Any] = [{"type": "text", "text": content}]
        else:
            blocks = [dict(block) if isinstance(block, dict) else block for block in content]
        if blocks and isinstance(blocks[-1], dict):
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
        result[i] = SystemMessage(content=blocks)
        break
    return result
