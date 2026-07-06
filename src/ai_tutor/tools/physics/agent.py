"""Physics domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `physics_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import GroupToolName, ToolGroupAgent, make_group_tool
from ai_tutor.tools.physics.tools import (
    coulombs_law,
    kinematics_final_velocity,
    kinetic_energy,
    momentum,
    ohms_law,
    potential_energy,
    power,
    wave_speed,
    work_done,
)

_AGENT = ToolGroupAgent(
    name="physics",
    tools=[
        kinematics_final_velocity,
        kinetic_energy,
        ohms_law,
        potential_energy,
        momentum,
        work_done,
        power,
        wave_speed,
        coulombs_law,
    ],
    system_prompt=(
        "You are a physics sub-agent. Never compute results yourself — "
        "always call your tools. Answer with just the result(s), concisely."
    ),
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
