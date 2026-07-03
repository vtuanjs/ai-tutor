"""Tests for the sample math tools: safe evaluation and structured errors."""

import pytest

from ai_tutor.tools import TOOL_REGISTRY, resolve_tools
from ai_tutor.tools.math_tools import calculate, solve_equation


class TestCalculate:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 3 * 4", "14"),
            ("(2 + 3) * 4", "20"),
            ("7 / 2", "3.5"),
            ("7 // 2", "3"),
            ("7 % 3", "1"),
            ("2 ** 10", "1024"),
            ("-5 + 2", "-3"),
            ("sqrt(3**2 + 4**2)", "5"),
            ("abs(-4.5)", "4.5"),
            ("round(2.675, 2)", "2.67"),
        ],
    )
    def test_arithmetic_operations(self, expression: str, expected: str):
        assert calculate.invoke({"expression": expression}) == expected

    def test_constants(self):
        assert calculate.invoke({"expression": "pi"}).startswith("3.14159")

    def test_division_by_zero_returns_error_string(self):
        assert calculate.invoke({"expression": "1 / 0"}) == "Error: division by zero."

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('true')",
            "().__class__",
            "open('/etc/passwd')",
            "x + 1",
            "[1, 2]",
            "'a' * 3",
        ],
    )
    def test_unsafe_or_unsupported_input_rejected(self, expression: str):
        assert calculate.invoke({"expression": expression}).startswith("Error:")

    def test_huge_exponent_rejected(self):
        assert "exponent too large" in calculate.invoke({"expression": "9 ** 999999"})


class TestSolveEquation:
    def test_quadratic_two_roots(self):
        result = solve_equation.invoke({"a": 1, "b": -5, "c": 6})
        assert "x1 = 2" in result and "x2 = 3" in result

    def test_quadratic_double_root(self):
        assert "x = 3" in solve_equation.invoke({"a": 1, "b": -6, "c": 9})

    def test_quadratic_no_real_roots(self):
        assert "No real roots" in solve_equation.invoke({"a": 1, "b": 0, "c": 1})

    def test_linear(self):
        assert "x = 4" in solve_equation.invoke({"a": 0, "b": 2, "c": -8})

    def test_contradiction(self):
        assert "No solution" in solve_equation.invoke({"a": 0, "b": 0, "c": 5})

    def test_identity(self):
        assert "Every x" in solve_equation.invoke({"a": 0, "b": 0, "c": 0})


class TestRegistry:
    def test_registry_contains_sample_tools(self):
        assert {"calculate", "solve_equation"} <= set(TOOL_REGISTRY)

    def test_resolve_ignores_unknown_names(self):
        tools = resolve_tools(["calculate", "not_a_tool"])
        assert [t.name for t in tools] == ["calculate"]

    def test_resolve_empty(self):
        assert resolve_tools(None) == []
        assert resolve_tools([]) == []
