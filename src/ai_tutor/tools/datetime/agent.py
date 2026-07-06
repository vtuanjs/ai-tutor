"""Datetime domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `datetime_tools_agent` (see `ai_tutor.tools.group_agent`).
"""

from ai_tutor.tools.datetime.tools import RAW_TOOLS
from ai_tutor.tools.group_agent import GroupToolName, ToolGroupAgent, make_group_tool

_AGENT = ToolGroupAgent(
    name="datetime",
    tools=RAW_TOOLS,
    system_prompt=(
        "You are a calendar-arithmetic sub-agent. Never count dates or guess "
        "'now' yourself — always call your tools. Answer with just the "
        "result(s), concisely."
    ),
)

datetime_tools_agent = make_group_tool(
    GroupToolName.DATETIME,
    "Delegate a date arithmetic question (days between dates, adding days "
    "to a date, day of the week, leap years, age in years, business days) "
    "or a request for the current date/time to the datetime tool group. Use "
    "this instead of counting dates or guessing 'now' yourself. Example: "
    'datetime_tools_agent("how many days between 2024-01-01 and '
    '2024-03-01?") -> "60."',
    _AGENT,
)
