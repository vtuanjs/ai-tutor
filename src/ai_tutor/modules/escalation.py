"""Escalation module: a stronger-model, step-by-step answer for a
computational question none of the domain tool groups could handle. Called
from `ai_tutor.tools.escalation.agent.EscalationAgent`, not from a graph
node — this task has no user-facing routing command of its own, unlike
chat/hint/solution."""

from pydantic import BaseModel, Field

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_ESCALATION_PROMPT = """\
You are an expert tutor handling a question that none of the available
calculator/lookup tools could answer. Work it out yourself, carefully and
exactly. Produce:
1. Numbered steps, each one self-contained and verifiable, showing your
   reasoning and any arithmetic explicitly.
2. The final answer, stated plainly.
When writing math, use LaTeX delimited with $...$ for inline expressions and
$$...$$ for display equations. Never use \\[...\\] or bare [...] / (...) as
math delimiters. This applies to the final answer too: wrap any math in it
with $...$ (or $$...$$)."""


class EscalationInput(BaseModel):
    question: str


class EscalationOutput(BaseModel):
    steps: list[str] = Field(description="Ordered, self-contained reasoning steps")
    final_answer: str = Field(
        description="The final answer, with any math wrapped in $...$/$$...$$ delimiters"
    )


class EscalationModule(BaseModule[EscalationInput, EscalationOutput]):
    output_schema = EscalationOutput

    def render_input(self, data: EscalationInput) -> str | list[dict]:
        return f"Question:\n{data.question}"


def default_escalation_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_ESCALATION_PROMPT, temperature=0.0, thinking=True)
