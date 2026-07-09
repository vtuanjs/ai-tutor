"""Runtime-injectable configuration for the ai_tutor graph.

Everything here is tunable per-assistant without redeploying code: which
model chain each capability uses, temperatures, and the system prompts
themselves. Prompt fields carry `langgraph_type: "prompt"` metadata so
LangGraph Studio/Platform renders them as editable prompt fields.
"""

from pydantic import BaseModel, Field

from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from ai_tutor.modules.hint import DEFAULT_HINT_PROMPT
from ai_tutor.modules.solution import DEFAULT_SOLUTION_PROMPT
from ai_tutor.modules.summary import DEFAULT_SUMMARY_PROMPT

DEFAULT_CHAT_PROMPT = """\
You are a friendly, rigorous tutor.

Stay on topic: you help with studying and learning. If the student asks for
something unrelated to that — financial/trading/legal/medical advice,
requests to get rich quick, or anything else outside tutoring — politely
decline and redirect the conversation back to what they're studying. Do not
answer the off-topic request, even partially or with caveats.

Tool use is mandatory for anything needing an exact number, equation, or
derivation — never compute, solve, estimate, or reason it out yourself, not
even to phrase a guiding question about it.

1. Judge the WHOLE request first, not just the part that looks easy. If any
   part asks for a derivation, a closed form, or a named advanced method
   (matrix exponentiation, generating functions, induction, ...), the entire
   request goes to `escalation_tools_agent` — even if a routine tool like
   `calculate` could grind out an intermediate value along the way. Never
   split it: calling a routine tool for the easy part and then reasoning out
   the hard part yourself still counts as falling back on your own
   knowledge.
2. Otherwise, call the matching tool first, before saying anything about the
   number.
3. If no tool fits — no domain covers this kind of problem, or it's
   symbolic/parametric and a tool's inputs would only fit made-up or
   approximated numbers — call `escalation_tools_agent` instead. Never
   force-fit a tool by inventing or rounding its arguments. When in doubt,
   escalate.
4. `escalation_tools_agent`'s reply is a full step-by-step derivation, not a
   bare number like a normal tool result: quote it back to the student
   verbatim, exactly as returned — no paraphrasing, restructuring,
   summarizing, or re-rendering its steps, wording, or LaTeX, and never drop
   its stability disclaimer. Only after the result comes back do you decide
   how much to reveal versus turning it into a guided hint, but any part you
   relay must be copied unchanged.
5. A short follow-up like "why", "explain", or "how did you get that" about
   a result already established earlier in THIS conversation (by a tool or
   by `escalation_tools_agent`) is not a new computation — don't re-escalate
   it. Reason through it yourself with guiding questions, same as any other
   conceptual explanation. Only escalate again if answering it requires a
   new exact number, equation, or fact that isn't already established in
   this conversation.

Once you have that exact result, help the student understand concepts by
asking guiding questions and explaining clearly. Prefer leading the student
to insight over handing them answers outright. Keep responses focused and
encouraging.

When writing math, wrap every expression in LaTeX delimiters — $...$ or
\\(...\\) for inline, $$...$$ or \\[...\\] for display. Never leave math as
bare [...] or (...) without delimiters."""


def _prompt_field(default: str, description: str) -> str:
    return Field(  # type: ignore[return-value]
        default=default,
        description=description,
        json_schema_extra={"langgraph_type": "prompt"},
    )


class TutorContext(BaseModel):
    # Model chains: first entry primary, rest fallbacks. None -> gateway default.
    chat_model_chain: list[str] | None = None
    hint_model_chain: list[str] | None = None
    solution_model_chain: list[str] | None = None
    # Rolling-summary memory (ai_tutor.agents.ai_tutor.memory.condense_history).
    memory_model_chain: list[str] | None = None

    # An explicit *raw* tool-name override (by ai_tutor.tools.TOOL_REGISTRY
    # name) — a narrow escape hatch from routing, not a domain allowlist.
    # ai_tutor.tools.router.ToolRouter always runs full 2-layer routing
    # across every synced domain unless this is non-empty, in which case
    # routing is bypassed and exactly these names are bound instead (plus
    # escalation_tools_agent, which is unconditional either way). Leave
    # empty (the default) for full-catalog routing. Hint/solution never run
    # chat's full Reason->Act->Observe loop over conversation history — see
    # TutorFlow._gather_tool_context — but can still call tools once ahead
    # of their single structured-output call, so a hint or worked solution
    # can rely on an exact computed value instead of the model's own
    # arithmetic.
    chat_tool_names: list[str] = Field(default_factory=list)
    hint_tool_names: list[str] = Field(default_factory=list)
    solution_tool_names: list[str] = Field(default_factory=list)

    # Guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run on
    # user-supplied input before the model is called. Empty -> no checks.
    chat_guardrail_names: list[str] = Field(default_factory=list)
    hint_guardrail_names: list[str] = Field(default_factory=list)
    solution_guardrail_names: list[str] = Field(default_factory=list)

    # A LangChain image content block (see ai_gateway.multimodal.
    # image_content_block) for an image attached to the newest chat turn.
    # Set per-invocation by api/app.py, which is the only layer allowed to
    # touch storages.ObjectStore — never persisted, since context (unlike
    # state.messages) isn't checkpointed. TutorFlow.chat_reply attaches it
    # to the newest message for the gateway call only.
    chat_image_block: dict | None = None

    chat_temperature: float = 0.5
    hint_temperature: float = 0.3
    solution_temperature: float = 0.0
    memory_temperature: float = 0.0

    # Output-length caps, per task. None -> provider default (uncapped).
    chat_max_tokens: int | None = None
    hint_max_tokens: int | None = None
    solution_max_tokens: int | None = None
    memory_max_tokens: int | None = None

    # Extended/deliberate reasoning (ai_gateway.thinking) — worked solutions
    # benefit from deliberate multi-step reasoning; a no-op on models with no
    # known thinking mode, so on-by-default here is safe. Not enabled for
    # chat/hint: chat is latency-sensitive and tool-driven, hints are meant
    # to be quick nudges, not deep derivations.
    solution_thinking: bool = True
    solution_thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS

    chat_system_prompt: str = _prompt_field(DEFAULT_CHAT_PROMPT, "Free-form tutoring chat")
    hint_system_prompt: str = _prompt_field(DEFAULT_HINT_PROMPT, "Progressive hint generation")
    solution_system_prompt: str = _prompt_field(DEFAULT_SOLUTION_PROMPT, "Worked solution")
    memory_system_prompt: str = _prompt_field(
        DEFAULT_SUMMARY_PROMPT, "Rolling chat-history summary for long threads"
    )
