"""Hint generation module: produces progressive hints without revealing the answer."""

from pydantic import BaseModel, Field

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_HINT_PROMPT = """\
You are a patient tutor. Given a student's question (and their attempt, if any),
produce 2-3 progressive hints that guide the student toward the solution WITHOUT
revealing the final answer. Each hint should unlock the next step of thinking.
Hint 1 must be the gentlest nudge; the last hint may set up the final step but
must still stop short of stating the answer. When writing math, use LaTeX
delimited with $...$ for inline expressions and $$...$$ for display equations.
Never use \\[...\\] or bare [...] / (...) as math delimiters."""


class HintInput(BaseModel):
    question: str
    student_attempt: str | None = None
    # A `data:` URI for an image of the question, if the student attached one.
    image_url: str | None = None


class HintOutput(BaseModel):
    hints: list[str] = Field(min_length=1, max_length=3)


class HintModule(BaseModule[HintInput, HintOutput]):
    output_schema = HintOutput

    def render_input(self, data: HintInput) -> str | list[dict]:
        parts = [f"Question:\n{data.question}"]
        if data.student_attempt:
            parts.append(f"Student's attempt so far:\n{data.student_attempt}")
        text = "\n\n".join(parts)
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_hint_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_HINT_PROMPT, temperature=0.3)
