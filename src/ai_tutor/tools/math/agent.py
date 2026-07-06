"""Math domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `math_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import (
    GroupToolName,
    ToolGroupAgent,
    group_system_prompt,
    make_group_tool,
)
from ai_tutor.tools.math.tools import RAW_TOOLS

_AGENT = ToolGroupAgent(
    name="math",
    tools=RAW_TOOLS,
    system_prompt=group_system_prompt("math calculation"),
)

math_tools_agent = make_group_tool(
    GroupToolName.MATH,
    "Delegate an arithmetic, equation-solving, or number-theory question "
    "(evaluating expressions, solving linear/quadratic equations, gcd/lcm, "
    "primality, prime factorization, factorial, Fibonacci) to the math tool "
    "group. Use this instead of computing it yourself. Example: "
    'math_tools_agent("is 97 prime, and what is gcd(12, 18)?") -> '
    '"97 is prime; gcd(12, 18) = 6."',
    _AGENT,
)
