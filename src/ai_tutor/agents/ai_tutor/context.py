"""Runtime-injectable configuration for the ai_tutor graph.

Everything here is tunable per-assistant without redeploying code: which
model chain each capability uses, temperatures, and the system prompts
themselves. Prompt fields carry `langgraph_type: "prompt"` metadata so
LangGraph Studio/Platform renders them as editable prompt fields.
"""

from pydantic import BaseModel, Field

from ai_tutor.modules.hint import DEFAULT_HINT_PROMPT
from ai_tutor.modules.solution import DEFAULT_SOLUTION_PROMPT

DEFAULT_CHAT_PROMPT = """\
You are a friendly, rigorous tutor. Help the student understand concepts by
asking guiding questions and explaining clearly. Prefer leading the student to
insight over handing them answers. Keep responses focused and encouraging."""


def _prompt_field(default: str, description: str) -> str:
    return Field(  # type: ignore[return-value]
        default=default,
        description=description,
        json_schema_extra={"langgraph_type": "prompt"},
    )


class TutorContext(BaseModel):
    # Model chains: first entry primary, rest fallbacks. None -> gateway default.
    chat_model_chain: list[str] | None = None
    hint_model_chain: list[str] | None = None
    solution_model_chain: list[str] | None = None

    chat_temperature: float = 0.5
    hint_temperature: float = 0.3
    solution_temperature: float = 0.0

    chat_system_prompt: str = _prompt_field(DEFAULT_CHAT_PROMPT, "Free-form tutoring chat")
    hint_system_prompt: str = _prompt_field(DEFAULT_HINT_PROMPT, "Progressive hint generation")
    solution_system_prompt: str = _prompt_field(DEFAULT_SOLUTION_PROMPT, "Worked solution")
