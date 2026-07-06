"""Physics domain: introductory mechanics and circuits tools, plus the
`physics_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.physics.agent import physics_tools_agent as GROUP_TOOL
from ai_tutor.tools.physics.tools import RAW_TOOLS

__all__ = ["GROUP_TOOL", "RAW_TOOLS"]
