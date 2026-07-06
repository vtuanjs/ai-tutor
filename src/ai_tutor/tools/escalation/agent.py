"""Escalation tool group: the catch-all the orchestrator delegates to when
none of the domain tool groups (math, physics, chemistry, ...) cover a
computational question. Unlike every other group under `ai_tutor/tools/`,
this one has no raw domain tools of its own and isn't a `ToolGroupAgent` —
its whole job is one stronger-model, thinking-mode call
(`ai_tutor.modules.escalation.EscalationModule`), with a best-effort
semantic-reuse check in front of it and a best-effort persistence step
after it, so a developer can later turn a recurring gap into a real tool.

`EscalationAgent` only needs an async `.run(query) -> str` method to be
wrapped by `ai_tutor.tools.group_agent.make_group_tool` — that function
doesn't require its `agent` argument to be a `ToolGroupAgent` specifically.
"""

import logging

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.embeddings import embed_text
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from ai_tutor.modules.base import ModuleConfig
from ai_tutor.modules.escalation import DEFAULT_ESCALATION_PROMPT, EscalationInput, EscalationModule
from ai_tutor.settings import get_settings as get_tutor_settings
from ai_tutor.status import StatusStage, emit_status
from ai_tutor.task_type import TaskType
from ai_tutor.tool_names import GroupToolName
from ai_tutor.tools.group_agent import make_group_tool
from middlewares.request_id import request_id_var, thread_id_var, user_id_var
from storages.postgres.models import ToolEscalation
from storages.providers import get_escalation_store

logger = logging.getLogger(__name__)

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
        embedding = await embed_text(query)

        if embedding is not None:
            hit = await self._find_similar(embedding, settings.escalation_similarity_threshold)
            if hit is not None:
                return _format_answer(hit.steps, hit.final_answer)

        emit_status(StatusStage.ESCALATING)
        model_chain = settings.model_chain_for(TaskType.ESCALATION, input_chars=len(query))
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

        if embedding is not None:
            await self._save(query, model_chain or [], output.steps, output.final_answer, embedding)

        return _format_answer(output.steps, output.final_answer)

    async def _find_similar(
        self, embedding: list[float], threshold: float
    ) -> ToolEscalation | None:
        try:
            async with get_escalation_store() as store:
                return await store.find_similar(
                    tool_group=_TOOL_GROUP, embedding=embedding, threshold=threshold
                )
        except Exception as exc:  # noqa: BLE001 — best-effort, escalate as normal on failure
            logger.warning("escalation: reuse lookup failed: %s", exc)
            return None

    async def _save(
        self,
        question: str,
        model_chain: list[str],
        steps: list[str],
        final_answer: str,
        embedding: list[float],
    ) -> None:
        try:
            async with get_escalation_store() as store:
                await store.save(
                    tool_group=_TOOL_GROUP,
                    question=question,
                    model_chain=model_chain,
                    thinking_budget_tokens=DEFAULT_THINKING_BUDGET_TOKENS,
                    steps=steps,
                    final_answer=final_answer,
                    embedding=embedding,
                    thread_id=_optional_str(thread_id_var.get()),
                    user_id=_optional_user_id(user_id_var.get()),
                    request_id=_optional_str(request_id_var.get()),
                )
        except Exception as exc:  # noqa: BLE001 — persistence is best-effort, never blocks the reply
            logger.warning("escalation: persistence failed: %s", exc)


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
