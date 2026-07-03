"""Measurement domain: unit conversion and geometry tools, plus the
`measurement_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.measurement.agent import measurement_tools_agent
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

RAW_TOOLS = [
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
]

__all__ = [
    "RAW_TOOLS",
    "convert_length",
    "convert_weight",
    "convert_temperature",
    "convert_volume",
    "convert_speed",
    "circle_properties",
    "rectangle_properties",
    "triangle_area",
    "right_triangle_hypotenuse",
    "trapezoid_area",
    "sphere_volume",
    "cylinder_volume",
    "measurement_tools_agent",
]
