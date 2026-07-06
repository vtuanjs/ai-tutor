"""Tools layer: external capabilities the model can request during a call.

Each domain lives in its own package below (`math/`, `text/`,
`measurement/`, `quant/`, `datetime/`, `physics/`, `chemistry/`), each with:
- `tools.py` — the raw `@tool`s, typed schema + selection-prompt docstring
- `agent.py` — a `ToolGroupAgent` (see `group_agent.py`) that wraps those
  raw tools behind one `<domain>_tools_agent` tool
- `__init__.py` — re-exports both, plus `RAW_TOOLS` for this module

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
from ai_tutor.tools.chemistry import (
    chemistry_tools_agent,
    dilution,
    ideal_gas_law,
    molarity,
    moles_from_mass,
    percent_yield,
    ph_from_concentration,
)
from ai_tutor.tools.datetime import (
    add_days_to_date,
    age_in_years,
    business_days_between,
    datetime_tools_agent,
    day_of_week,
    days_between_dates,
    is_leap_year,
)
from ai_tutor.tools.escalation import escalation_tools_agent
from ai_tutor.tools.math import (
    calculate,
    factorial,
    fibonacci,
    gcd_lcm,
    is_perfect_square,
    is_prime,
    math_tools_agent,
    prime_factors,
    solve_equation,
)
from ai_tutor.tools.measurement import (
    circle_properties,
    convert_length,
    convert_speed,
    convert_temperature,
    convert_volume,
    convert_weight,
    cylinder_volume,
    measurement_tools_agent,
    rectangle_properties,
    right_triangle_hypotenuse,
    sphere_volume,
    trapezoid_area,
    triangle_area,
)
from ai_tutor.tools.physics import (
    coulombs_law,
    kinematics_final_velocity,
    kinetic_energy,
    momentum,
    ohms_law,
    physics_tools_agent,
    potential_energy,
    power,
    wave_speed,
    work_done,
)
from ai_tutor.tools.quant import (
    compound_interest,
    descriptive_stats,
    loan_monthly_payment,
    percentage_change,
    quant_tools_agent,
    simple_interest,
    standard_deviation,
    variance,
    z_score,
)
from ai_tutor.tools.text import (
    change_case,
    count_occurrences,
    count_words,
    find_and_replace,
    from_base64,
    is_palindrome,
    reverse_string,
    text_tools_agent,
    to_base64,
    url_decode,
    url_encode,
)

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

GROUP_TOOLS: list[BaseTool] = [
    math_tools_agent,
    text_tools_agent,
    measurement_tools_agent,
    quant_tools_agent,
    datetime_tools_agent,
    physics_tools_agent,
    chemistry_tools_agent,
    escalation_tools_agent,
]

_RAW_TOOLS: list[BaseTool] = [tool for domain in _DOMAINS for tool in domain.RAW_TOOLS]

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (*_RAW_TOOLS, *GROUP_TOOLS)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = [
    "TOOL_REGISTRY",
    "resolve_tools",
    "GROUP_TOOLS",
    "calculate",
    "solve_equation",
    "is_prime",
    "prime_factors",
    "gcd_lcm",
    "factorial",
    "fibonacci",
    "is_perfect_square",
    "math_tools_agent",
    "reverse_string",
    "count_words",
    "change_case",
    "find_and_replace",
    "is_palindrome",
    "count_occurrences",
    "to_base64",
    "from_base64",
    "url_encode",
    "url_decode",
    "text_tools_agent",
    "convert_length",
    "convert_weight",
    "convert_temperature",
    "convert_volume",
    "convert_speed",
    "circle_properties",
    "rectangle_properties",
    "triangle_area",
    "right_triangle_hypotenuse",
    "trapezoid_area",
    "sphere_volume",
    "cylinder_volume",
    "measurement_tools_agent",
    "descriptive_stats",
    "standard_deviation",
    "variance",
    "z_score",
    "compound_interest",
    "simple_interest",
    "percentage_change",
    "loan_monthly_payment",
    "quant_tools_agent",
    "days_between_dates",
    "add_days_to_date",
    "day_of_week",
    "is_leap_year",
    "age_in_years",
    "business_days_between",
    "datetime_tools_agent",
    "kinematics_final_velocity",
    "kinetic_energy",
    "ohms_law",
    "potential_energy",
    "momentum",
    "work_done",
    "power",
    "wave_speed",
    "coulombs_law",
    "physics_tools_agent",
    "molarity",
    "moles_from_mass",
    "ideal_gas_law",
    "ph_from_concentration",
    "dilution",
    "percent_yield",
    "chemistry_tools_agent",
    "escalation_tools_agent",
]
