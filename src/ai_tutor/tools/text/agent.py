"""Text domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `text_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool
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

_AGENT = ToolGroupAgent(
    name="text",
    tools=[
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
    ],
    system_prompt=(
        "You are a text-processing sub-agent. Use your tools to transform, "
        "measure, or encode/decode text exactly — never retype or transform "
        "text yourself. Answer with just the result, concisely."
    ),
)

text_tools_agent = make_group_tool(
    "text_tools_agent",
    "Delegate a text manipulation question (reversing, case conversion, "
    "find-and-replace, word/character counts, palindrome checks, counting "
    "occurrences, base64 or URL encode/decode) to the text tool group. Use "
    "this instead of transforming text yourself. Example: text_tools_agent("
    "\"reverse 'hello' and count its words\") -> \"'olleh'; 1 words, 5 "
    'characters."',
    _AGENT,
)
