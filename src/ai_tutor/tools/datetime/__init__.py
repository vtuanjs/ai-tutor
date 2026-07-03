"""Datetime domain: calendar arithmetic tools, plus the
`datetime_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.datetime.agent import datetime_tools_agent
from ai_tutor.tools.datetime.tools import (
    add_days_to_date,
    age_in_years,
    business_days_between,
    day_of_week,
    days_between_dates,
    get_current_time,
    is_leap_year,
)

RAW_TOOLS = [
    days_between_dates,
    add_days_to_date,
    day_of_week,
    is_leap_year,
    age_in_years,
    business_days_between,
    get_current_time,
]

__all__ = [
    "RAW_TOOLS",
    "days_between_dates",
    "add_days_to_date",
    "day_of_week",
    "is_leap_year",
    "age_in_years",
    "business_days_between",
    "get_current_time",
    "datetime_tools_agent",
]
