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

from ai_tutor.tools import chemistry as chemistry_domain
from ai_tutor.tools import datetime as datetime_domain
from ai_tutor.tools import escalation as escalation_domain
from ai_tutor.tools import math as math_domain
from ai_tutor.tools import measurement as measurement_domain
from ai_tutor.tools import physics as physics_domain
from ai_tutor.tools import quant as quant_domain
from ai_tutor.tools import text as text_domain

_DOMAINS = (
    math_domain,
    text_domain,
    measurement_domain,
    quant_domain,
    datetime_domain,
    physics_domain,
    chemistry_domain,
    escalation_domain,
)

GROUP_TOOLS: list[BaseTool] = [domain.GROUP_TOOL for domain in _DOMAINS]

_RAW_TOOLS: list[BaseTool] = [tool for domain in _DOMAINS for tool in domain.RAW_TOOLS]

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (*_RAW_TOOLS, *GROUP_TOOLS)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = ["GROUP_TOOLS", "TOOL_REGISTRY", "resolve_tools"]
