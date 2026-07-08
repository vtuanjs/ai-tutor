"""Solution generation module: full worked solution with steps and final answer."""

from pydantic import BaseModel, Field

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_SOLUTION_PROMPT = """\
You are an expert tutor writing a worked solution. Given a question, produce:
1. A short overview of the approach.
2. Numbered solution steps, each one self-contained and verifiable.
3. The final answer, stated plainly.
Show reasoning at the level a student can follow. When writing math, wrap every
expression in LaTeX delimiters — $...$ or \\(...\\) for inline, $$...$$ or
\\[...\\] for display. Never leave math as bare [...] or (...) without
delimiters. This applies to the final answer too: wrap any math in it, including
words like "or"/"and" joining multiple values, e.g. $x = 2 \\text{ or } x = 3$.

Example
Question: Solve $x^2 - 5x + 6 = 0$.
Overview: This is a quadratic that factors cleanly, so solve it by finding
two numbers that multiply to the constant term and add to the linear
coefficient, then apply the zero-product property.
Steps:
1. Compare $x^2 - 5x + 6$ to the standard form $x^2 + bx + c$: here $b = -5$
   and $c = 6$, so look for two numbers whose product is $6$ and sum is $-5$.
2. Those numbers are $-2$ and $-3$, since $(-2) \\cdot (-3) = 6$ and
   $(-2) + (-3) = -5$. So the expression factors as $(x - 2)(x - 3) = 0$.
3. By the zero-product property, either $x - 2 = 0$ or $x - 3 = 0$, giving
   $x = 2$ or $x = 3$.
Final answer: $x = 2 \\text{ or } x = 3$"""


class SolutionInput(BaseModel):
    question: str
    # A `data:` URI for an image of the question, if one was attached.
    image_url: str | None = None
    # Exact tool results gathered ahead of this call (see
    # TutorFlow._gather_tool_context) — e.g. a computed value from
    # physics_tools_agent — so the worked solution can build on a verified
    # number instead of the model doing the arithmetic itself.
    tool_context: str | None = None
    # Nearest-matching worked example(s) from the few-shot example bank
    # (see ai_tutor.examples.retriever.format_examples), on top of the fixed
    # example already baked into DEFAULT_SOLUTION_PROMPT — dynamic grounding
    # for the specific question asked, not a replacement for the static one.
    few_shot_examples: str | None = None


class SolutionOutput(BaseModel):
    overview: str = Field(description="One-paragraph approach summary")
    steps: list[str] = Field(description="Ordered worked-solution steps")
    final_answer: str = Field(
        description="The final answer, with any math wrapped in LaTeX delimiters"
    )


class SolutionModule(BaseModule[SolutionInput, SolutionOutput]):
    output_schema = SolutionOutput

    def render_input(self, data: SolutionInput) -> str | list[dict]:
        text = f"Question:\n{data.question}"
        if data.tool_context:
            text += (
                f"\n\nVerified tool results (rely on these, don't recompute):\n{data.tool_context}"
            )
        if data.few_shot_examples:
            text += f"\n\n{data.few_shot_examples}"
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_solution_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_SOLUTION_PROMPT, temperature=0.0)
