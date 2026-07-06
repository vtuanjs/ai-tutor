"""Measurement domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `measurement_tools_agent` (see `ai_tutor.tools.group_agent`).
"""

from ai_tutor.tools.group_agent import (
    GroupToolName,
    ToolGroupAgent,
    group_system_prompt,
    make_group_tool,
)
from ai_tutor.tools.measurement.tools import RAW_TOOLS

_AGENT = ToolGroupAgent(
    name="measurement",
    tools=RAW_TOOLS,
    system_prompt=group_system_prompt("measurement"),
)

measurement_tools_agent = make_group_tool(
    GroupToolName.MEASUREMENT,
    "Delegate a unit conversion (length, weight, temperature, volume, "
    "speed) or geometry (area, perimeter, volume of circles, rectangles, "
    "triangles, trapezoids, spheres, cylinders) question to the measurement "
    "tool group. Use this instead of doing the conversion or formula "
    'yourself. Example: measurement_tools_agent("convert 5 miles to km and '
    'find the area of a circle with radius 3") -> "5 mi = 8.04672 km; area '
    '= 28.27433388."',
    _AGENT,
)
