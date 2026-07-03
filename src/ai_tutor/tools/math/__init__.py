"""Math domain: arithmetic, equation-solving, and number theory tools,
plus the `math_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.math.agent import math_tools_agent
from ai_tutor.tools.math.tools import (
    calculate,
    factorial,
    fibonacci,
    gcd_lcm,
    is_perfect_square,
    is_prime,
    prime_factors,
    solve_equation,
)

RAW_TOOLS = [
    calculate,
    solve_equation,
    is_prime,
    prime_factors,
    gcd_lcm,
    factorial,
    fibonacci,
    is_perfect_square,
]

__all__ = [
    "RAW_TOOLS",
    "calculate",
    "solve_equation",
    "is_prime",
    "prime_factors",
    "gcd_lcm",
    "factorial",
    "fibonacci",
    "is_perfect_square",
    "math_tools_agent",
]
