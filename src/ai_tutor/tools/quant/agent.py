"""Quant domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `quant_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import (
    GroupToolName,
    ToolGroupAgent,
    group_system_prompt,
    make_group_tool,
)
from ai_tutor.tools.quant.tools import RAW_TOOLS

_AGENT = ToolGroupAgent(
    name="quant",
    tools=RAW_TOOLS,
    system_prompt=group_system_prompt("quantitative"),
)

quant_tools_agent = make_group_tool(
    GroupToolName.QUANT,
    "Delegate a statistics (mean/median/mode, standard deviation, variance, "
    "z-score) or finance (compound/simple interest, percentage change, loan "
    "payments) question to the quant tool group. Use this instead of doing "
    'the arithmetic yourself. Example: quant_tools_agent("what is the mean '
    'of [1, 2, 3, 4] and the simple interest on 1000 at 5% for 3 years?") -> '
    '"mean = 2.5; interest = 150."',
    _AGENT,
)
