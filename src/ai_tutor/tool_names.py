"""`GroupToolName` on its own module directly under `ai_tutor/`, not
inside `ai_tutor/tools/`: any import of a `tools` submodule runs
`tools/__init__.py`, which imports every domain's `agent.py`, which
imports `ai_tutor.settings` (via `group_agent.py`) — importing the enum
from inside the package would circle back into `settings.py`'s
`task_tools` default, which also needs this enum.
"""

from enum import StrEnum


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
