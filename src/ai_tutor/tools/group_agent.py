"""`make_group_tool` wraps an agent's `.run(query) -> str` coroutine as a
single model-invokable tool. The only remaining consumer is
`ai_tutor.tools.escalation.agent.EscalationAgent` — the catch-all tool the
orchestrator delegates to when no narrowed domain tool set covers a
computational question. (Formerly this module also defined
`ToolGroupAgent`, a per-domain Reason->Act->Observe sub-agent each compute
domain wrapped its raw tools in; removed once the 2-layer router started
binding raw tools directly in every case, making the extra LLM loop
redundant.)
"""

from typing import Protocol

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ai_tutor.tool_names import GroupToolName

__all__ = ["GroupToolName", "make_group_tool"]


class _RunnableAgent(Protocol):
    async def run(self, query: str) -> str: ...


class _GroupQuery(BaseModel):
    query: str = Field(
        description="A natural-language question for this tool group's sub-agent to answer "
        "using its own tools. Include every number/value needed to compute the answer."
    )


def make_group_tool(name: str, description: str, agent: _RunnableAgent) -> BaseTool:
    """Wrap any object with an async `.run(query) -> str` method as a single
    model-invokable tool named `name`."""

    async def _run(query: str) -> str:
        return await agent.run(query)

    return StructuredTool.from_function(
        name=name,
        description=description,
        args_schema=_GroupQuery,
        coroutine=_run,
    )
