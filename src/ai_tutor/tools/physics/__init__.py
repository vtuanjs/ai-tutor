"""Physics domain: introductory mechanics and circuits tools, plus the
`physics_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.physics.agent import physics_tools_agent
from ai_tutor.tools.physics.tools import (
    kinematics_final_velocity,
    kinetic_energy,
    ohms_law,
    potential_energy,
)

RAW_TOOLS = [kinematics_final_velocity, kinetic_energy, ohms_law, potential_energy]

__all__ = [
    "RAW_TOOLS",
    "kinematics_final_velocity",
    "kinetic_energy",
    "ohms_law",
    "potential_energy",
    "physics_tools_agent",
]
