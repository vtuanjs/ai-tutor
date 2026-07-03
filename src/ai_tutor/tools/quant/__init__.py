"""Quant domain: descriptive statistics and finance tools, plus the
`quant_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.quant.agent import quant_tools_agent
from ai_tutor.tools.quant.tools import (
    compound_interest,
    descriptive_stats,
    loan_monthly_payment,
    percentage_change,
    simple_interest,
    standard_deviation,
    variance,
    z_score,
)

RAW_TOOLS = [
    descriptive_stats,
    standard_deviation,
    variance,
    z_score,
    compound_interest,
    simple_interest,
    percentage_change,
    loan_monthly_payment,
]

__all__ = [
    "RAW_TOOLS",
    "descriptive_stats",
    "standard_deviation",
    "variance",
    "z_score",
    "compound_interest",
    "simple_interest",
    "percentage_change",
    "loan_monthly_payment",
    "quant_tools_agent",
]
