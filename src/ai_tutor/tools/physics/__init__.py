"""Physics domain: introductory mechanics and circuits tools, plus the
`physics_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.physics.agent import physics_tools_agent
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

RAW_TOOLS = [
    kinematics_final_velocity,
    kinetic_energy,
    ohms_law,
    potential_energy,
    momentum,
    work_done,
    power,
    wave_speed,
    coulombs_law,
]

__all__ = [
    "RAW_TOOLS",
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
]
