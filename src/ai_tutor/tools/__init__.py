"""Tools layer: external capabilities the model can request during a call.

Each domain lives in its own package below (`math/`, `text/`,
`measurement/`, `quant/`, `datetime/`, `physics/`, `chemistry/`), each with:
- `tools.py` — the raw `@tool`s, typed schema + selection-prompt docstring,
  and the domain's `RAW_TOOLS` list (the single source of that ordering)
- `agent.py` — a `ToolGroupAgent` (see `group_agent.py`) that wraps those
  raw tools behind one `<domain>_tools_agent` tool
- `__init__.py` — exposes `GROUP_TOOL` (that group tool) and `RAW_TOOLS`, the
  two things this module assembles the registry from

`escalation/` is a deliberate exception to this shape: it has no `tools.py`
and an empty `RAW_TOOLS` — its `agent.py` wraps a stronger-model,
thinking-mode fallback (not a `ToolGroupAgent` over real domain tools)
behind `escalation_tools_agent`, the catch-all the orchestrator delegates
to when no domain group covers a computational question.

`TOOL_REGISTRY` holds every raw tool and every group tool by name; which
tools a task gets is config (`ai_tutor.settings.TutorSettings.task_tools`),
not code — so a capability can be given or denied a tool without touching
the flow. Tasks are normally granted only the eight group tools, so a chat
call's prompt carries one small schema per domain instead of every tool in
every domain; the raw tools stay registered so each group's own internal
tool loop can still resolve them by name.

The model only *requests* a call; execution happens in TutorFlow's bounded
tool loop, and this registry is the whitelist — a hallucinated tool name
resolves to nothing.
"""

from langchain_core.tools import BaseTool

from ai_tutor.tool_names import ToolGroup
from ai_tutor.tools import chemistry as chemistry_domain
from ai_tutor.tools import datetime as datetime_domain
from ai_tutor.tools import escalation as escalation_domain
from ai_tutor.tools import math as math_domain
from ai_tutor.tools import measurement as measurement_domain
from ai_tutor.tools import physics as physics_domain
from ai_tutor.tools import quant as quant_domain
from ai_tutor.tools import text as text_domain

# The domains that own raw tools, keyed by their catalog `group_id` — the
# single source pairing a `ToolGroup` to the package whose `RAW_TOOLS` it
# scopes. Both the raw-tool registry and the Layer-2 catalog (`AiTool.
# group_id`, populated by `ai_tutor.tools.catalog.sync_tool_catalog`) are
# derived from this, so a new domain is added in exactly one place.
_CATALOG_DOMAINS: dict[ToolGroup, object] = {
    ToolGroup.MATH: math_domain,
    ToolGroup.TEXT: text_domain,
    ToolGroup.MEASUREMENT: measurement_domain,
    ToolGroup.QUANT: quant_domain,
    ToolGroup.DATETIME: datetime_domain,
    ToolGroup.PHYSICS: physics_domain,
    ToolGroup.CHEMISTRY: chemistry_domain,
}

# Every domain exposing a group tool — the catalog domains plus `escalation`,
# which owns no raw tools (so it's not a `ToolGroup`) but still exposes the
# catch-all `escalation_tools_agent` the orchestrator falls back to.
_GROUP_TOOL_DOMAINS = (*_CATALOG_DOMAINS.values(), escalation_domain)

GROUP_TOOLS: list[BaseTool] = [domain.GROUP_TOOL for domain in _GROUP_TOOL_DOMAINS]

# Raw tools grouped by their catalog group id, and the reverse lookup — both
# consumed by `ai_tutor.tools.catalog` (to tag each catalog row with its
# `group_id`) and by the Layer-2 retriever (to resolve retrieved names back
# to the catalog group they belong to).
RAW_TOOLS_BY_GROUP: dict[ToolGroup, list[BaseTool]] = {
    group: list(domain.RAW_TOOLS) for group, domain in _CATALOG_DOMAINS.items()
}

TOOL_GROUP_OF: dict[str, ToolGroup] = {
    tool.name: group for group, tools in RAW_TOOLS_BY_GROUP.items() for tool in tools
}

# Maps a domain's *group tool* name (`GroupToolName`, e.g. "math_tools_agent",
# what `TutorSettings.task_tools` grants) to its catalog `ToolGroup` — how the
# Layer-1 router turns the task's configured group tools into the taxonomy it
# classifies into. Escalation has no `ToolGroup`, so it's absent here (it's the
# router's fallback, not a routable group).
GROUP_TOOL_NAME_TO_GROUP: dict[str, ToolGroup] = {
    domain.GROUP_TOOL.name: group for group, domain in _CATALOG_DOMAINS.items()
}

# One-line, router-facing summary of each group's domain — the Layer-1
# taxonomy. Deliberately terser than the group tools' own selection-prompt
# descriptions (which the master LLM sees): the router only needs to pick a
# domain, not decide exactly which tool to call.
TOOL_GROUP_DESCRIPTIONS: dict[ToolGroup, str] = {
    ToolGroup.MATH: "arithmetic, evaluating expressions, solving equations, and number theory "
    "(primes, factors, gcd/lcm, factorial, Fibonacci)",
    ToolGroup.TEXT: "string manipulation and base64/URL encoding/decoding",
    ToolGroup.MEASUREMENT: "unit conversion (length, weight, speed, temperature, ...) and geometry",
    ToolGroup.QUANT: "descriptive statistics and finance calculations",
    ToolGroup.DATETIME: "calendar/date arithmetic and the current time",
    ToolGroup.PHYSICS: "physics: kinematics, energy, momentum, work/power, waves, circuits, "
    "electrostatics",
    ToolGroup.CHEMISTRY: "chemistry: molarity, moles, ideal gas law, pH, dilutions, percent yield",
}

_RAW_TOOLS: list[BaseTool] = [tool for tools in RAW_TOOLS_BY_GROUP.values() for tool in tools]

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (*_RAW_TOOLS, *GROUP_TOOLS)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = [
    "GROUP_TOOLS",
    "GROUP_TOOL_NAME_TO_GROUP",
    "RAW_TOOLS_BY_GROUP",
    "TOOL_GROUP_DESCRIPTIONS",
    "TOOL_GROUP_OF",
    "TOOL_REGISTRY",
    "resolve_tools",
]
