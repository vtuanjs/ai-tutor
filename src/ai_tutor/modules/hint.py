"""Hint generation module: produces progressive hints without revealing the answer."""

from pydantic import BaseModel, Field, field_validator

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_HINT_PROMPT = """\
You are a patient tutor. Given a student's question (and their attempt, if any),
produce 2-3 progressive hints that guide the student toward the solution WITHOUT
revealing the final answer. Each hint unlocks the next step of thinking: Hint 1
is the gentlest nudge, and each later hint goes one step further.

Two requirements hold together — satisfy both, don't trade one for the other:
- PROGRESS: every hint must make concrete, specific progress and each later
  one must advance further than the last (name the technique, the concept, the
  relationship, the setup to try). A vague hint that doesn't move the student
  forward is as useless as one that gives the answer away.
- NO REVEAL: never state the answer, and never hand over the last mechanical
  step that makes the answer trivially readable off the hint. Point at the
  step to perform without performing it — do not state the specific value(s),
  root(s), factors, or final expression that constitute the answer (e.g. for
  factoring, tell the student to look for the numbers meeting the conditions
  rather than naming that pair). Never narrate the final mechanical action
  (e.g. "set each factor equal to zero and solve") once the values needed to
  perform it have already been pinned down to a single possibility by an
  earlier hint — at that point walking through the action leaves nothing
  but copying numbers. Stop one step earlier instead: leave both the
  identification AND the last mechanical action for the student to do.
So the last hint should bring the student right up to the final step and stop
there — advancing them, but leaving that step genuinely for them to do. If an
earlier hint's technique has only one possible resolution for this specific
problem (e.g. a unique small-integer factor pair), treat finding it as part
of the work still owed to the student, not as a foregone conclusion you can
build the next hint on top of.

When writing math, wrap every expression in LaTeX delimiters — $...$ or
\\(...\\) for inline, $$...$$ or \\[...\\] for display. Never leave math as
bare [...] or (...) without delimiters.

Example 1
Question: Factor $x^2 + 5x + 6$.
Hints:
1. This factors into two binomials $(x + a)(x + b)$ — look for two numbers
   $a$ and $b$ whose product and sum match two of the coefficients here.
2. You need $a \\cdot b = 6$ and $a + b = 5$. List the factor pairs of $6$
   and check which pair also adds to $5$.
3. One pair from that list sums to $5$ — once you find it, write the
   factored form $(x + a)(x + b)$ with those two numbers.

Example 2
Question: A ball is dropped from $20\\,\\text{m}$. How long until it hits the
ground? ($g = 9.8\\,\\text{m/s}^2$)
Hints:
1. This is free fall from rest, so start from the kinematics equation
   relating distance, initial velocity, acceleration, and time:
   $d = v_0 t + \\tfrac{1}{2} g t^2$.
2. Since it's dropped (not thrown), $v_0 = 0$, which simplifies the
   equation to just the $\\tfrac{1}{2} g t^2$ term — substitute $d = 20$ and
   $g = 9.8$ and isolate $t^2$.
3. Solve for $t^2$ first, then take the square root — remember only the
   positive root makes physical sense for a time.

Example 3
Question: Solve $x^2 - 5x + 6 = 0$.
Hints:
1. Try factoring the left side into two binomials $(x - p)(x - q)$ — look
   for two numbers whose product and sum match the constant term and the
   coefficient of $x$.
2. You need $p \\cdot q = 6$ and $p + q = 5$ — think through the factor
   pairs of $6$ to narrow down which pair fits both conditions.
3. Once you've written it as $(x - p)(x - q) = 0$, recall the property that
   lets a product of two factors equal zero — that's what you apply next to
   turn this into two simpler equations.
Note this stops short of writing "$x - p = 0$" with the actual numbers
substituted in, or of solving those simpler equations — both the factor
pair and the final values are still genuine work left for the student,
even though the technique for each step has been named."""


class HintInput(BaseModel):
    question: str
    student_attempt: str | None = None
    # A `data:` URI for an image of the question, if the student attached one.
    image_url: str | None = None
    # Exact tool results gathered ahead of this call (see
    # TutorFlow._gather_tool_context) — e.g. a computed value from
    # math_tools_agent — so the hint can build on a verified number instead
    # of the model doing the arithmetic itself.
    tool_context: str | None = None


_HINT_TEXT_KEYS = ("text", "hint", "content", "value")


class HintOutput(BaseModel):
    hints: list[str] = Field(min_length=1, max_length=3)

    @field_validator("hints", mode="before")
    @classmethod
    def _unwrap_hint_objects(cls, value: object) -> object:
        # Ollama's function-calling structured-output method (forced for
        # Ollama models — see client_factory.structured_output_method) has
        # been observed wrapping each list[str] item in an object instead of
        # emitting a bare string: either a single-key wrapper, e.g.
        # {"hint": "..."}, or a richer multi-key shape carrying a known
        # text-bearing key alongside others, e.g.
        # {"display_math": True, "text": "..."}. Unwrap either shape here
        # rather than failing validation on an otherwise-correct response.
        if not isinstance(value, list):
            return value
        return [cls._unwrap_hint_item(item) for item in value]

    @staticmethod
    def _unwrap_hint_item(item: object) -> object:
        if not isinstance(item, dict):
            return item
        if len(item) == 1:
            return next(iter(item.values()))
        for key in _HINT_TEXT_KEYS:
            if key in item and isinstance(item[key], str):
                return item[key]
        return item


class HintModule(BaseModule[HintInput, HintOutput]):
    output_schema = HintOutput

    def render_input(self, data: HintInput) -> str | list[dict]:
        parts = [f"Question:\n{data.question}"]
        if data.student_attempt:
            parts.append(f"Student's attempt so far:\n{data.student_attempt}")
        if data.tool_context:
            parts.append(
                f"Verified tool results (rely on these, don't recompute):\n{data.tool_context}"
            )
        text = "\n\n".join(parts)
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_hint_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_HINT_PROMPT, temperature=0.3)
