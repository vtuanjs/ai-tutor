"""Physics domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `physics_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import (
    GroupToolName,
    ToolGroupAgent,
    group_system_prompt,
    make_group_tool,
)
from ai_tutor.tools.physics.tools import RAW_TOOLS

_AGENT = ToolGroupAgent(
    name="physics",
    tools=RAW_TOOLS,
    system_prompt=group_system_prompt("physics"),
)

physics_tools_agent = make_group_tool(
    GroupToolName.PHYSICS,
    "Delegate an introductory physics question (final velocity under "
    "constant acceleration, kinetic energy, Ohm's law, gravitational "
    "potential energy, momentum, work, power, wave speed, Coulomb's law) to "
    "the physics tool group. Use this instead of doing the formula "
    'arithmetic yourself. Example: physics_tools_agent("kinetic energy of a '
    '2kg object moving at 3 m/s") -> "9 joules."',
    _AGENT,
)
