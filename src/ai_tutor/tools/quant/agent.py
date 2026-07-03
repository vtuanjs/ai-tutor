"""Quant domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `quant_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool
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

_AGENT = ToolGroupAgent(
    name="quant",
    tools=[
        descriptive_stats,
        standard_deviation,
        variance,
        z_score,
        compound_interest,
        simple_interest,
        percentage_change,
        loan_monthly_payment,
    ],
    system_prompt=(
        "You are a quantitative sub-agent. Use your tools to compute exact "
        "statistics (mean, median, mode, standard deviation, variance, "
        "z-score) and finance figures (interest, percentage change, loan "
        "payments) — never do this arithmetic yourself. Answer with just the "
        "result(s), concisely."
    ),
)

quant_tools_agent = make_group_tool(
    "quant_tools_agent",
    "Delegate a statistics (mean/median/mode, standard deviation, variance, "
    "z-score) or finance (compound/simple interest, percentage change, loan "
    "payments) question to the quant tool group. Use this instead of doing "
    'the arithmetic yourself. Example: quant_tools_agent("what is the mean '
    'of [1, 2, 3, 4] and the simple interest on 1000 at 5% for 3 years?") -> '
    '"mean = 2.5; interest = 150."',
    _AGENT,
)
