"""Text domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `text_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.group_agent import GroupToolName, ToolGroupAgent, make_group_tool
from ai_tutor.tools.text.tools import RAW_TOOLS

_AGENT = ToolGroupAgent(
    name="text",
    tools=RAW_TOOLS,
    system_prompt=(
        "You are a text-processing sub-agent. Never transform text yourself — "
        "always call your tools. Answer with just the result, concisely."
    ),
)

text_tools_agent = make_group_tool(
    GroupToolName.TEXT,
    "Delegate a text manipulation question (reversing, case conversion, "
    "find-and-replace, word/character counts, palindrome checks, counting "
    "occurrences, base64 or URL encode/decode) to the text tool group. Use "
    "this instead of transforming text yourself. Example: text_tools_agent("
    "\"reverse 'hello' and count its words\") -> \"'olleh'; 1 words, 5 "
    'characters."',
    _AGENT,
)
