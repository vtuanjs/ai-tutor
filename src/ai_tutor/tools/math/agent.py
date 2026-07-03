"""Math domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `math_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool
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

_AGENT = ToolGroupAgent(
    name="math",
    tools=[
        calculate,
        solve_equation,
        is_prime,
        prime_factors,
        gcd_lcm,
        factorial,
        fibonacci,
        is_perfect_square,
    ],
    system_prompt=(
        "You are a math calculation sub-agent. Use your tools to compute exact "
        "results for arithmetic, equation-solving, and number theory questions — "
        "never do the arithmetic yourself. Answer with just the result(s), concisely."
    ),
)

math_tools_agent = make_group_tool(
    "math_tools_agent",
    "Delegate an arithmetic, equation-solving, or number-theory question "
    "(evaluating expressions, solving linear/quadratic equations, gcd/lcm, "
    "primality, prime factorization, factorial, Fibonacci) to the math tool "
    "group. Use this instead of computing it yourself. Example: "
    'math_tools_agent("is 97 prime, and what is gcd(12, 18)?") -> '
    '"97 is prime; gcd(12, 18) = 6."',
    _AGENT,
)
