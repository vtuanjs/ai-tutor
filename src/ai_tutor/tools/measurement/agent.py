"""Measurement domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `measurement_tools_agent` (see `ai_tutor.tools.group_agent`).
"""

from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool
from ai_tutor.tools.measurement.tools import (
    circle_properties,
    convert_length,
    convert_speed,
    convert_temperature,
    convert_volume,
    convert_weight,
    cylinder_volume,
    rectangle_properties,
    right_triangle_hypotenuse,
    sphere_volume,
    trapezoid_area,
    triangle_area,
)

_AGENT = ToolGroupAgent(
    name="measurement",
    tools=[
        convert_length,
        convert_weight,
        convert_temperature,
        convert_volume,
        convert_speed,
        circle_properties,
        rectangle_properties,
        triangle_area,
        right_triangle_hypotenuse,
        trapezoid_area,
        sphere_volume,
        cylinder_volume,
    ],
    system_prompt=(
        "You are a measurement sub-agent. Use your tools to convert between "
        "units and compute geometric areas/volumes/perimeters exactly — never "
        "do the unit or formula arithmetic yourself. Answer with just the "
        "result(s), concisely."
    ),
)

measurement_tools_agent = make_group_tool(
    "measurement_tools_agent",
    "Delegate a unit conversion (length, weight, temperature, volume, "
    "speed) or geometry (area, perimeter, volume of circles, rectangles, "
    "triangles, trapezoids, spheres, cylinders) question to the measurement "
    "tool group. Use this instead of doing the conversion or formula "
    'yourself. Example: measurement_tools_agent("convert 5 miles to km and '
    'find the area of a circle with radius 3") -> "5 mi = 8.04672 km; area '
    '= 28.27433388."',
    _AGENT,
)
