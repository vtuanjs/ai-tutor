"""Physics domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `physics_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool
from ai_tutor.tools.physics.tools import (
    kinematics_final_velocity,
    kinetic_energy,
    ohms_law,
    potential_energy,
)

_AGENT = ToolGroupAgent(
    name="physics",
    tools=[kinematics_final_velocity, kinetic_energy, ohms_law, potential_energy],
    system_prompt=(
        "You are a physics sub-agent. Use your tools to compute exact results "
        "for kinematics, energy, and circuit formulas — never do the plug-and-"
        "chug arithmetic yourself. Answer with just the result(s), concisely."
    ),
)

physics_tools_agent = make_group_tool(
    "physics_tools_agent",
    "Delegate an introductory physics question (final velocity under "
    "constant acceleration, kinetic energy, Ohm's law, gravitational "
    "potential energy) to the physics tool group. Use this instead of doing "
    'the formula arithmetic yourself. Example: physics_tools_agent("kinetic '
    'energy of a 2kg object moving at 3 m/s") -> "9 joules."',
    _AGENT,
)
