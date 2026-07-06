"""Shared group tool-agent infrastructure: a bounded Reason -> Act -> Observe
loop scoped to one domain's tools, exposed to the caller as a single tool
call. Each domain package under `ai_tutor/tools/` (e.g. `tools/math/`)
builds one `ToolGroupAgent` in its own `agent.py` from the raw tools in its
`tools.py`.

Why this exists: once `TOOL_REGISTRY` holds dozens of tools, binding all of
them to one chat call bloats the prompt with every tool's schema plus every
intermediate tool-call/result message. Grouping related tools behind one
sub-agent means the orchestrator's context only ever carries one small tool
schema and one text answer per domain — the sub-agent's own tool-selection
reasoning and intermediate results stay in its own isolated message list and
are never appended to the orchestrator's history.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.settings import get_settings as get_gateway_settings
from ai_tutor.settings import get_settings as get_tutor_settings
from ai_tutor.status import StatusStage, emit_status
from ai_tutor.tool_names import GroupToolName

logger = logging.getLogger(__name__)

__all__ = ["GroupToolName", "ToolGroupAgent", "group_system_prompt", "make_group_tool"]


def group_system_prompt(role: str) -> str:
    """The system prompt shared by the compute-style domain sub-agents. A few
    domains (text, datetime) phrase the "don't do it yourself" clause
    differently and pass their own prompt instead."""
    return (
        f"You are a {role} sub-agent. Never compute results yourself — always "
        "call your tools. Answer with just the result(s), concisely."
    )


class ToolGroupAgent:
    """Runs `query` against a fixed subset of tools in an isolated message
    history, returning one final text answer (or a structured error string,
    never raising)."""

    def __init__(
        self,
        name: str,
        tools: list[BaseTool],
        system_prompt: str,
        model_chain: list[str] | None = None,
        gateway: AIGateway | None = None,
    ):
        self.name = name
        self.tools = tools
        self.system_prompt = system_prompt
        self.model_chain = model_chain or get_gateway_settings().group_tool_model_chain
        self.gateway = gateway or get_gateway()
        self._by_name = {t.name: t for t in tools}

    async def run(self, query: str) -> str:
        messages: list[AIMessage | HumanMessage | SystemMessage | ToolMessage] = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=query),
        ]
        max_group_tool_rounds = get_tutor_settings().max_group_tool_rounds
        any_tool_succeeded = False
        nudged_toward_tool_use = False
        for round_num in range(max_group_tool_rounds):
            try:
                reply = await self.gateway.chat(
                    messages, model_chain=self.model_chain, temperature=0.0, tools=self.tools
                )
            except GatewayError as exc:
                logger.warning(
                    "group agent %s: no tool-capable model available: %s", self.name, exc
                )
                return f"Error: {self.name} tool group is unavailable: {exc}"

            calls = getattr(reply, "tool_calls", None)
            if not calls:
                # A weaker model sometimes gives up in plain text before any
                # tool call has actually succeeded — either skipping tool use
                # entirely, or (as seen with cheap/free models) calling the
                # wrong tool with mismatched arguments, getting a validation
                # error back, and then conceding instead of retrying with the
                # right tool. Both are premature: nudge back toward tool use,
                # once, as long as nothing has actually worked yet. A
                # plain-text reply *after* a tool has already produced a real
                # result is the normal, legitimate way this loop ends.
                if not any_tool_succeeded and not nudged_toward_tool_use:
                    nudged_toward_tool_use = True
                    messages.append(reply)
                    messages.append(
                        HumanMessage(
                            content="You must answer by calling one of your tools, not in "
                            "plain text. If truly none of your tools apply, say so explicitly."
                        )
                    )
                    continue
                return str(reply.content)

            logger.debug(
                "group agent %s round %d: tool calls=%s",
                self.name,
                round_num,
                [call["name"] for call in calls],
            )
            messages.append(reply)
            for call in calls:
                tool = self._by_name.get(call["name"])
                if tool is None:
                    content = f"Error: unknown tool {call['name']!r} in group {self.name!r}."
                else:
                    emit_status(StatusStage.CALLING_TOOL, tool=call["name"])
                    try:
                        content = str(await tool.ainvoke(call["args"]))
                    except Exception as exc:  # noqa: BLE001 — surfaced to the sub-agent model
                        content = f"Error: tool {call['name']!r} failed: {exc}"
                if not content.startswith("Error:"):
                    any_tool_succeeded = True
                messages.append(
                    ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])
                )

        # Round budget exhausted: force a final answer from whatever tool
        # observations were already gathered, instead of discarding them —
        # mirrors the orchestrator's own post-tool-loop fallback (tutor_flow).
        logger.warning(
            "group agent %s: round budget exhausted, forcing a final answer from %d rounds "
            "of tool observations",
            self.name,
            max_group_tool_rounds,
        )
        try:
            reply = await self.gateway.chat(messages, model_chain=self.model_chain, temperature=0.0)
        except GatewayError as exc:
            return (
                f"Error: {self.name} tool group exceeded its internal tool-call budget and "
                f"could not summarize partial results: {exc}"
            )
        return str(reply.content)


class _GroupQuery(BaseModel):
    query: str = Field(
        description="A natural-language question for this tool group's sub-agent to answer "
        "using its own tools. Include every number/value needed to compute the answer."
    )


def make_group_tool(name: str, description: str, agent: ToolGroupAgent) -> BaseTool:
    """Wrap a `ToolGroupAgent` as a single model-invokable tool named `name`."""

    async def _run(query: str) -> str:
        return await agent.run(query)

    return StructuredTool.from_function(
        name=name,
        description=description,
        args_schema=_GroupQuery,
        coroutine=_run,
    )
