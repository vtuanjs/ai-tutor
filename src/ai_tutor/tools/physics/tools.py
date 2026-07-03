"""Raw physics domain tools: introductory mechanics and circuits formulas,
which are easy to misapply (wrong unit, transposed variable) without a
computation aid. Wrapped as a single sub-agent for callers in
`ai_tutor.tools.physics.agent`.
"""

from langchain_core.tools import tool

_MAX_MAGNITUDE = 1e15


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.10g}"


@tool
def kinematics_final_velocity(initial_velocity: float, acceleration: float, time: float) -> str:
    """Compute final velocity under constant acceleration exactly: v = v0 +
    a*t. Use this instead of doing the arithmetic yourself. Example:
    kinematics_final_velocity(0, 9.8, 5) -> "49".
    """
    if time < 0:
        return "Error: time must be non-negative."
    if any(abs(x) > _MAX_MAGNITUDE for x in (initial_velocity, acceleration, time)):
        return "Error: inputs out of supported range."
    return _format_number(initial_velocity + acceleration * time)


@tool
def kinetic_energy(mass: float, velocity: float) -> str:
    """Compute kinetic energy exactly: KE = 0.5 * m * v^2 (mass in kg,
    velocity in m/s, result in joules). Use this instead of doing the
    arithmetic yourself. Example: kinetic_energy(2, 3) -> "9".
    """
    if mass < 0:
        return "Error: mass must be non-negative."
    if abs(mass) > _MAX_MAGNITUDE or abs(velocity) > _MAX_MAGNITUDE:
        return "Error: inputs out of supported range."
    return _format_number(0.5 * mass * velocity**2)


@tool
def ohms_law(
    voltage: float | None = None, current: float | None = None, resistance: float | None = None
) -> str:
    """Solve Ohm's law (V = I * R) for whichever one of voltage, current, or
    resistance is left as None, given the other two. Exactly one argument
    must be omitted. Use this instead of rearranging the formula yourself.
    Example: ohms_law(voltage=12, resistance=4) -> "current = 3".
    """
    provided = {"voltage": voltage, "current": current, "resistance": resistance}
    missing = [name for name, value in provided.items() if value is None]
    if len(missing) != 1:
        return "Error: provide exactly two of voltage, current, resistance and omit the third."
    if missing == ["voltage"]:
        return f"voltage = {_format_number(current * resistance)}"
    if missing == ["current"]:
        if resistance == 0:
            return "Error: resistance must not be zero."
        return f"current = {_format_number(voltage / resistance)}"
    if current == 0:
        return "Error: current must not be zero."
    return f"resistance = {_format_number(voltage / current)}"


_STANDARD_GRAVITY = 9.80665


@tool
def potential_energy(mass: float, height: float, gravity: float = _STANDARD_GRAVITY) -> str:
    """Compute gravitational potential energy exactly: PE = m * g * h (mass
    in kg, height in m, gravity in m/s^2, defaulting to Earth's 9.80665).
    Use this instead of doing the arithmetic yourself. Example:
    potential_energy(2, 10) -> "196.133".
    """
    if mass < 0 or height < 0:
        return "Error: mass and height must be non-negative."
    if any(abs(x) > _MAX_MAGNITUDE for x in (mass, height, gravity)):
        return "Error: inputs out of supported range."
    return _format_number(mass * gravity * height)
