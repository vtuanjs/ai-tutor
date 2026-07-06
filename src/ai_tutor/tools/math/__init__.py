"""Math domain: arithmetic, equation-solving, and number theory tools,
plus the `math_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.math.agent import math_tools_agent as GROUP_TOOL
from ai_tutor.tools.math.tools import RAW_TOOLS

__all__ = ["GROUP_TOOL", "RAW_TOOLS"]
