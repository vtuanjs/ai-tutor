"""`GroupToolName` on its own module directly under `ai_tutor/`, not
inside `ai_tutor/tools/`: any import of a `tools` submodule runs
`tools/__init__.py`, which imports every domain's `agent.py`, which
imports `ai_tutor.settings` (via `group_agent.py`) — importing the enum
from inside the package would circle back into `settings.py`'s
`task_tools` default, which also needs this enum.
"""

from enum import StrEnum


class ToolGroup(StrEnum):
    """Catalog group id a raw tool belongs to — the vocabulary the Layer-1
    intent router (`ai_tutor.modules.router`) classifies a request into, and
    the `group_id` column the Layer-2 tool catalog (`storages.postgres.
    AiTool`) filters on before ranking by embedding similarity. One member
    per domain that owns raw tools; `escalation` is deliberately absent — it
    has no raw tools of its own and is the catch-all fallback the router
    falls back to, not a retrievable group. Distinct from `GroupToolName`
    (the registry *tool* names, `*_tools_agent`): a group id names the
    domain, a group-tool name names the sub-agent tool. Kept in this
    dependency-free module for the same circular-import reason as
    `GroupToolName`."""

    MATH = "math"
    TEXT = "text"
    MEASUREMENT = "measurement"
    QUANT = "quant"
    DATETIME = "datetime"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"


class GroupToolName(StrEnum):
    """The registry name each domain's group tool is exposed under (see
    each domain's `agent.py`) — the same fixed vocabulary is also retyped
    in `TutorSettings.task_tools`'s default and in eval cases'
    `expected_tool`, so it's `StrEnum` rather than a plain string constant:
    those fields stay `str`-typed (task_tools can also list raw tool
    names), but a member's value still compares/hashes equal to the
    literal it replaces."""

    MATH = "math_tools_agent"
    TEXT = "text_tools_agent"
    MEASUREMENT = "measurement_tools_agent"
    QUANT = "quant_tools_agent"
    DATETIME = "datetime_tools_agent"
    PHYSICS = "physics_tools_agent"
    CHEMISTRY = "chemistry_tools_agent"
    ESCALATION = "escalation_tools_agent"
