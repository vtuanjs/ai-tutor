"""Escalation tool group: the catch-all the orchestrator delegates to when
none of the domain tool groups (math, physics, chemistry, ...) cover a
computational question. Unlike every other group under `ai_tutor/tools/`,
this one has no raw domain tools of its own and isn't a `ToolGroupAgent` —
its whole job is one stronger-model, thinking-mode call
(`ai_tutor.modules.escalation.EscalationModule`), with a best-effort
semantic-reuse check in front of it and a best-effort persistence step
after it, so a developer can later turn a recurring gap into a real tool.

The semantic-reuse check/persistence is `ai_gateway.cache.SemanticCache`,
used standalone (not through `AIGateway.chat`'s own cache slot, since this
is a thinking-mode call — see that module's docstring) with a
`storages.postgres.PostgresEmbeddingCacheStore` (built via
`storages.providers.get_embedding_cache_store`) as its `EmbeddingCacheStore`
backend — its own `semantic_cache_entries` table, deliberately not the
`tool_escalations` audit trail (see `storages.postgres.models.
SemanticCacheEntry` for why merging them was wrong: a cache hit and an
audit-worthy escalation are different lifecycles). This module records
*every* run (hit or miss) in the audit trail via `storages.providers.
get_escalation_store` (already allowed to import `storages`, unlike
`ai_gateway`) — plus request tracing ids read from `middlewares.
request_id`'s context vars: `storages` can't import `middlewares` itself
(`middlewares` imports `auth`, which imports `storages` — circular), so
that read has to happen here. A fresh model call's audit row id is passed
to `cache.set(..., source_ref=...)` as `SemanticCacheEntry.source_ref`, so
promoting that escalation (`ai_tutor.tools.escalation.admin`) can invalidate
its cached answer via `storages.providers.invalidate_embedding_cache`.

`EscalationAgent` only needs an async `.run(query) -> str` method to be
wrapped by `ai_tutor.tools.group_agent.make_group_tool` — that function
doesn't require its `agent` argument to be a `ToolGroupAgent` specifically.
"""

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.cache import SemanticCache
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from ai_tutor.modules.base import ModuleConfig
from ai_tutor.modules.escalation import (
    DEFAULT_ESCALATION_PROMPT,
    EscalationInput,
    EscalationModule,
    EscalationOutput,
)
from ai_tutor.settings import get_settings as get_tutor_settings
from ai_tutor.status import StatusStage, emit_status
from ai_tutor.task_type import TaskType
from ai_tutor.tool_names import GroupToolName
from ai_tutor.tools.group_agent import make_group_tool
from middlewares.request_id import request_id_var, thread_id_var, user_id_var
from storages.providers import get_embedding_cache_store, get_escalation_store

# The escalation table's `tool_group` label — distinct from the registry
# tool name (GroupToolName.ESCALATION, "escalation_tools_agent") since this
# identifies the *domain* of the escalation, the same field other domains'
# escalations (if any are ever added) would use.
_TOOL_GROUP = "escalation"

_UNSET = "-"  # middlewares.request_id.*_var's sentinel default when unset.


def _optional_str(value: str) -> str | None:
    return None if value == _UNSET else value


def _optional_user_id(value: str) -> int | None:
    if value == _UNSET:
        return None
    try:
        return int(value)
    except ValueError:
        return None


STABILITY_NOTE = (
    "Note: this answer came from a fallback reasoning model, not a verified "
    "calculator tool — it may be wrong. Double-check it before relying on it."
)


def _format_answer(steps: list[str], final_answer: str) -> str:
    # Double newlines, not single — markdown collapses a single "\n" into a
    # space, which ran every "Step N:" together as one unreadable paragraph
    # instead of one line per step.
    numbered = "\n\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(steps))
    return f"{numbered}\n\nFinal answer: {final_answer}\n\n{STABILITY_NOTE}"


class EscalationAgent:
    """Runs `query` through the escalation flow: best-effort semantic reuse
    check, then (on a miss) the escalation module, then best-effort
    persistence. Never raises — a `GatewayError` or a storage failure both
    degrade to a structured error string or a skipped side-effect, same
    philosophy as `ToolGroupAgent`."""

    def __init__(self, gateway: AIGateway | None = None):
        self.gateway = gateway or get_gateway()

    async def run(self, query: str) -> str:
        settings = get_tutor_settings()
        model_chain = settings.model_chain_for(TaskType.ESCALATION, input_chars=len(query))
        cache = SemanticCache(
            backend=get_embedding_cache_store(), threshold=settings.escalation_similarity_threshold
        )

        cached = await cache.get(
            query, model_chain=model_chain or [], temperature=0.0, schema=EscalationOutput
        )
        if cached is not None:
            return _format_answer(cached.steps, cached.final_answer)

        emit_status(StatusStage.ESCALATING)
        module = EscalationModule(
            ModuleConfig(
                model_chain=model_chain,
                system_prompt=DEFAULT_ESCALATION_PROMPT,
                temperature=0.0,
                thinking=True,
            ),
            gateway=self.gateway,
        )
        try:
            emit_status(StatusStage.THINKING)
            output = await module.run(EscalationInput(question=query))
        except GatewayError as exc:
            return f"Error: escalation tool group is unavailable: {exc}"

        escalation_id = await self._record_escalation(query, model_chain, output)
        await cache.set(
            query,
            output,
            model_chain=model_chain or [],
            temperature=0.0,
            schema=EscalationOutput,
            source_ref=escalation_id,
        )
        return _format_answer(output.steps, output.final_answer)

    async def _record_escalation(
        self, query: str, model_chain: list[str] | None, output: EscalationOutput
    ) -> str | None:
        """Best-effort write to the `tool_escalations` audit trail — a
        failure here must never block the reply, same philosophy as the
        cache lookup/save. Returns the new row's id (used as `SemanticCache
        Entry.source_ref`, so promoting this escalation can invalidate its
        cached answer) or `None` on failure."""
        try:
            async with get_escalation_store() as store:
                row = await store.save(
                    tool_group=_TOOL_GROUP,
                    question=query,
                    model_chain=model_chain or [],
                    thinking_budget_tokens=DEFAULT_THINKING_BUDGET_TOKENS,
                    reply_schema=EscalationOutput.__name__,
                    reply_payload=output.model_dump(mode="json"),
                    thread_id=_optional_str(thread_id_var.get()),
                    user_id=_optional_user_id(user_id_var.get()),
                    request_id=_optional_str(request_id_var.get()),
                )
            return row.id
        except Exception:  # noqa: BLE001 — best-effort audit trail, never blocks the reply
            return None


_AGENT = EscalationAgent()

escalation_tools_agent = make_group_tool(
    GroupToolName.ESCALATION,
    "Delegate a computational question to the escalation tool group when "
    "none of the other tool groups (math, text, measurement, quant, "
    "datetime, physics, chemistry) cover it. Uses a stronger model in "
    "extended-thinking mode to work the problem out step by step — use "
    "this instead of guessing or computing an uncovered case yourself. "
    'Example: escalation_tools_agent("integrate x^2 * sin(x) dx") -> '
    '"Step 1: ...\\nStep 2: ...\\nFinal answer: ...".',
    _AGENT,
)
