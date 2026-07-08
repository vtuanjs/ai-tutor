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
1. This factors into two binomials $(x + a)(x + b)$ — for this to expand
   back correctly, $a$ and $b$ must be two numbers whose product matches
   the constant term and whose sum matches the coefficient of $x$. Work
   through the small-integer possibilities systematically rather than
   guessing.
2. Once you've found the pair, write the factored form $(x + a)(x + b)$
   with those two numbers.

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
1. Try factoring the left side into two binomials $(x - p)(x - q)$ — for
   this to expand back correctly, $p$ and $q$ must be two numbers whose
   product matches the constant term and whose sum matches the coefficient
   of $x$. Since both numbers here are small integers, work through the
   possibilities systematically rather than guessing.
2. Once you've written it as $(x - p)(x - q) = 0$, recall the property that
   lets a product of two factors equal zero — that's what turns this into
   two simpler equations you can each solve for $x$.
Note this never states $p$ and $q$'s product and sum as two numbers to
combine in the same breath — for a problem with only one small-integer
resolution, spelling out both conditions together makes the pair readable
at a glance, which is exactly the kind of foregone conclusion the earlier
guidance warns against. Finding the pair, and then solving the two
resulting linear equations, are both left as genuine work for the
student."""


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
    # Nearest-matching worked example(s) from the few-shot example bank
    # (see ai_tutor.examples.retriever.format_examples), on top of the fixed
    # examples already baked into DEFAULT_HINT_PROMPT — dynamic grounding
    # for the specific question asked, not a replacement for the static ones.
    few_shot_examples: str | None = None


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
        if data.few_shot_examples:
            parts.append(data.few_shot_examples)
        text = "\n\n".join(parts)
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_hint_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_HINT_PROMPT, temperature=0.3)
