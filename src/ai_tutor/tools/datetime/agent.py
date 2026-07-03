"""Datetime domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `datetime_tools_agent` (see `ai_tutor.tools.group_agent`).
"""

from ai_tutor.tools.datetime.tools import (
    add_days_to_date,
    age_in_years,
    business_days_between,
    day_of_week,
    days_between_dates,
    get_current_time,
    is_leap_year,
)
from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool

_AGENT = ToolGroupAgent(
    name="datetime",
    tools=[
        days_between_dates,
        add_days_to_date,
        day_of_week,
        is_leap_year,
        age_in_years,
        business_days_between,
        get_current_time,
    ],
    system_prompt=(
        "You are a calendar-arithmetic sub-agent. Use your tools to compute "
        "exact date math (day spans, date shifts, weekdays, leap years, ages, "
        "business days) and to read the current date/time — never count on a "
        "calendar or guess 'now' yourself. Answer with just the result(s), "
        "concisely."
    ),
)

datetime_tools_agent = make_group_tool(
    "datetime_tools_agent",
    "Delegate a date arithmetic question (days between dates, adding days "
    "to a date, day of the week, leap years, age in years, business days) "
    "or a request for the current date/time to the datetime tool group. Use "
    "this instead of counting dates or guessing 'now' yourself. Example: "
    'datetime_tools_agent("how many days between 2024-01-01 and '
    '2024-03-01?") -> "60."',
    _AGENT,
)
