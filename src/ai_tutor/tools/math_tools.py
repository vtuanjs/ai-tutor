"""Sample math tools for the tutor: arithmetic operations and equation solving.

Design rules (the tool layer is a permission boundary, not a convenience):
- Tool descriptions are prompts — they say exactly when to use the tool.
- Arguments are validated before execution; failures return structured error
  strings the model can react to, never raw tracebacks.
- `calculate` evaluates expressions through a whitelisted AST walker — no
  `eval`, no names, no attribute access — so model-supplied input can't
  execute anything.
"""

import ast
import math
import operator
from typing import Any

from langchain_core.tools import tool

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

# Reject huge exponents before evaluating: 9**9**9 would hang the process.
_MAX_POW_EXPONENT = 1000


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"unsupported constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
            raise ValueError(f"exponent too large (max {_MAX_POW_EXPONENT})")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords:
            raise ValueError("only these functions are allowed: " + ", ".join(sorted(_FUNCTIONS)))
        return _FUNCTIONS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


def _format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.10g}" if isinstance(value, float) else str(value)


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Use this instead of doing
    arithmetic yourself whenever the user's problem needs a numeric result —
    LLM mental math is unreliable.

    Supports: + - * / // % **, parentheses, the constants pi and e, and the
    functions abs, round, sqrt, sin, cos, tan, log (natural), log10, exp,
    floor, ceil. Example: "sqrt(3**2 + 4**2)" -> "5".
    """
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "Error: division by zero."
    except (ValueError, SyntaxError, TypeError, OverflowError) as exc:
        return f"Error: could not evaluate {expression!r}: {exc}"
    return _format_number(result)


@tool
def solve_equation(a: float, b: float, c: float = 0.0) -> str:
    """Solve the equation a*x^2 + b*x + c = 0 for x. Use it for both
    quadratic (a != 0) and linear (a == 0, so b*x + c = 0) equations.
    Rewrite the student's equation into this form first, e.g.
    "x^2 = 5x - 6" becomes a=1, b=-5, c=6.

    Returns the real roots, or says when there are none (negative
    discriminant) or infinitely many (0 = 0).
    """
    if a == 0:
        if b == 0:
            return "Every x is a solution (0 = 0)." if c == 0 else "No solution (contradiction)."
        return f"Linear equation: x = {_format_number(-c / b)}"

    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return f"No real roots: discriminant = {_format_number(discriminant)} < 0."
    if discriminant == 0:
        return f"One (double) root: x = {_format_number(-b / (2 * a))}"
    sqrt_d = math.sqrt(discriminant)
    x1, x2 = (-b - sqrt_d) / (2 * a), (-b + sqrt_d) / (2 * a)
    return (
        f"Two real roots: x1 = {_format_number(x1)}, x2 = {_format_number(x2)} "
        f"(discriminant = {_format_number(discriminant)})"
    )
