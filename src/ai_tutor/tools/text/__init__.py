"""Text domain: string manipulation and text encoding/decoding tools, plus
the `text_tools_agent` sub-agent that wraps them (see `agent.py`)."""

from ai_tutor.tools.text.agent import text_tools_agent
from ai_tutor.tools.text.tools import (
    change_case,
    count_occurrences,
    count_words,
    find_and_replace,
    from_base64,
    is_palindrome,
    reverse_string,
    to_base64,
    url_decode,
    url_encode,
)

RAW_TOOLS = [
    reverse_string,
    count_words,
    change_case,
    find_and_replace,
    is_palindrome,
    count_occurrences,
    to_base64,
    from_base64,
    url_encode,
    url_decode,
]

__all__ = [
    "RAW_TOOLS",
    "reverse_string",
    "count_words",
    "change_case",
    "find_and_replace",
    "is_palindrome",
    "count_occurrences",
    "to_base64",
    "from_base64",
    "url_encode",
    "url_decode",
    "text_tools_agent",
]
