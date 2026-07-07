"""Tools layer: external capabilities the model can request during a call.

Each domain lives in its own package below (`math/`, `text/`,
`measurement/`, `quant/`, `datetime/`, `physics/`, `chemistry/`), each with:
- `tools.py` — the raw `@tool`s, typed schema + selection-prompt docstring,
  and the domain's `RAW_TOOLS` list (the single source of that ordering)
- `__init__.py` — exposes `RAW_TOOLS`, the thing this module assembles the
  registry and the Layer-2 catalog from

`escalation/` is the one domain that still has a "group tool" in the old
sense: it has no `tools.py`/raw tools of its own — its `agent.py` wraps a
stronger-model, thinking-mode fallback behind `escalation_tools_agent`
(built with `group_agent.make_group_tool`), the catch-all the orchestrator
delegates to when no domain's tools cover a computational question. Every
other domain's tools are selected and bound directly by the 2-layer router
(`ai_tutor.tools.router.ToolRouter`) — there is no per-domain sub-agent
anymore (see `group_agent.py`'s docstring for why that was removed).

`TOOL_REGISTRY` holds every raw tool plus `escalation_tools_agent` by name;
which tools a task may reach is config (`ai_tutor.settings.
TutorSettings.task_tools`), not code — a capability can be given or denied
a domain without touching the flow. `task_tools` grants *group tool names*
(`GroupToolName`, e.g. `math_tools_agent`) purely as a routing taxonomy
label (see `GROUP_TOOL_NAME_TO_GROUP`) and, for escalation, an actual
bindable tool — the router resolves a granted group name to that domain's
raw tools, never binds the taxonomy label itself.

The model only *requests* a call; execution happens in TutorFlow's bounded
tool loop, and this registry is the whitelist — a hallucinated tool name
resolves to nothing.
"""

from langchain_core.tools import BaseTool

from ai_tutor.tool_names import GroupToolName, ToolGroup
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

# `escalation_tools_agent` is the only remaining real "group tool" — a
# bindable `BaseTool`, unlike the other domains' group names (taxonomy
# labels only, see `GROUP_TOOL_NAME_TO_GROUP`).
GROUP_TOOLS: list[BaseTool] = [escalation_domain.GROUP_TOOL]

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
# Layer-1 router turns the task's configured group tool names into the
# taxonomy it classifies into. `GroupToolName` and `ToolGroup` share member
# names (both have `MATH`, `TEXT`, ...) by design, so the pairing is a plain
# name lookup. A `GroupToolName` member here is a config-time taxonomy label
# only (not a bindable tool, unlike escalation) — the router resolves it to
# that domain's `RAW_TOOLS_BY_GROUP` entry. Escalation has no `ToolGroup`, so
# it's absent here (it's the router's catch-all, not a routable group).
GROUP_TOOL_NAME_TO_GROUP: dict[str, ToolGroup] = {
    GroupToolName[group.name]: group for group in _CATALOG_DOMAINS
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
