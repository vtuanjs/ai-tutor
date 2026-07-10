"""Retrieves the nearest-matching worked example(s) for a student's actual
question from the few-shot example bank (`storages.postgres.
FewShotExample`, kept in sync by `examples.catalog.sync_examples`)
and formats them for prompt injection — the sole source of examples in
`DEFAULT_HINT_PROMPT`/`DEFAULT_SOLUTION_PROMPT`, which carry none of their
own.

Best-effort throughout, same degrade-gracefully rule as the 2-layer tool
router and `ai_gateway.cache.SemanticCache`: an embedding/DB failure means
"no examples this call," never a broken hint/solution reply — but unlike
those callers, there's no static fallback behind this one, so a retrieval
miss really does mean the model gets zero examples that call.
"""

import logging

from ai_gateway.embeddings import embed_text
from examples.bank import ExampleSpec
from modules.hint import HintOutput
from modules.solution import SolutionOutput
from observability.otel import observe, update_current_span
from storages.interface import ExampleOutputField
from storages.postgres.models import SpanKind
from storages.providers import get_few_shot_example_store
from tool_names import ToolDomain

logger = logging.getLogger(__name__)

# How many similar examples to inject per call — small on purpose: these
# stack on top of the prompt's own static examples, so a couple of the
# closest real matches is plenty of extra grounding without bloating the
# prompt.
DEFAULT_EXAMPLE_LIMIT = 2

_OUTPUT_TYPES: dict[ExampleOutputField, type] = {
    ExampleOutputField.HINT: HintOutput,
    ExampleOutputField.SOLUTION: SolutionOutput,
}


class ExampleRetriever:
    """Embeds a question and retrieves the nearest few-shot examples for one
    output shape (hint or solution) from the bank. A thin, stateless
    wrapper around `FewShotExampleStore.retrieve` — held on `TutorFlow` the
    same way `ToolRouter` is, so a call site doesn't have to know the
    embedding/store plumbing."""

    @observe(name="few_shot_example_retrieval", kind=SpanKind.FEW_SHOT_EXEMPLARS)
    async def retrieve(
        self,
        *,
        output_field: ExampleOutputField,
        question: str,
        limit: int = DEFAULT_EXAMPLE_LIMIT,
        domain: ToolDomain | None = None,
        grade: str | None = None,
        school: str | None = None,
    ) -> list[ExampleSpec]:
        """`domain`/`grade`/`school`, each optional, narrow the ranked
        candidates to matching rows before similarity ranking — e.g. pass
        the tool router's already-resolved `selection.domain` so a physics
        question can't surface a math example just because it embeds
        closer. `domain` is a hard filter; `grade`/`school` also admit rows
        with no grade/school set (a generic example applies everywhere).
        `None` (the default for each) leaves that dimension unscoped."""
        if not question:
            return []
        try:
            embedding = await embed_text(question)
            async with get_few_shot_example_store() as store:
                rows = await store.retrieve(
                    output_field=output_field,
                    embedding=embedding,
                    limit=limit,
                    domain_id=domain.value if domain else None,
                    grade=grade,
                    school=school,
                )
        except Exception as exc:  # noqa: BLE001 — best-effort, caller just gets no examples
            logger.warning("ExampleRetriever: retrieval failed: %s", exc)
            return []
        output_type = _OUTPUT_TYPES[output_field]
        examples = []
        for row in rows:
            try:
                output = output_type(**row["output"])
            except Exception as exc:  # noqa: BLE001 — a malformed stored row shouldn't break the call
                logger.warning("ExampleRetriever: malformed stored example skipped: %s", exc)
                continue
            examples.append(
                ExampleSpec(
                    key="",
                    question=row["question"],
                    **{output_field.value: output},
                )
            )
        # The raw vector-search result actually injected into the prompt —
        # without this, only the fact that retrieval ran was ever visible in
        # a trace, never which examples it surfaced (same gap the tool
        # router's exemplar spans close via `update_current_span`).
        update_current_span(metadata={"example_questions": [e.question for e in examples]})
        return examples


def _format_hint_example(index: int, example: ExampleSpec) -> str:
    assert example.hint_output is not None
    hints = "\n".join(f"{i}. {hint}" for i, hint in enumerate(example.hint_output.hints, start=1))
    return f"Example {index}\nQuestion: {example.question}\nHints:\n{hints}"


def _format_solution_example(index: int, example: ExampleSpec) -> str:
    assert example.solution_output is not None
    output = example.solution_output
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(output.steps, start=1))
    return (
        f"Example {index}\nQuestion: {example.question}\nOverview: {output.overview}\n"
        f"Steps:\n{steps}\nFinal answer: {output.final_answer}"
    )


def format_examples(output_field: ExampleOutputField, examples: list[ExampleSpec]) -> str | None:
    """Render retrieved examples as a "Similar worked examples" block for
    the module's rendered input (see `HintInput.few_shot_examples`/
    `SolutionInput.few_shot_examples`), or `None` when there's nothing to
    inject — the caller then omits the section entirely rather than
    rendering an empty header."""
    if not examples:
        return None
    formatter = (
        _format_hint_example
        if output_field == ExampleOutputField.HINT
        else _format_solution_example
    )
    blocks = [formatter(i, example) for i, example in enumerate(examples, start=1)]
    return "Similar worked examples:\n\n" + "\n\n".join(blocks)
