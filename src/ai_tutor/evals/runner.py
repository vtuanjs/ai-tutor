"""Golden-set eval runner — STRUCTURE ONLY."""

from pydantic import BaseModel, Field

from ai_tutor.task_type import TaskType


class EvalCase(BaseModel):
    """One golden-set case: an input plus the properties a passing output
    must satisfy. Criteria are named checks resolved by the runner (some
    code-evaluated, e.g. 'answer_not_in_hints'; some judge-evaluated,
    e.g. 'solution_correct')."""

    id: str
    task: TaskType
    question: str
    student_attempt: str | None = None
    criteria: list[str] = Field(min_length=1)


class EvalResult(BaseModel):
    case_id: str
    passed: bool
    scores: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None


async def run_golden_set(cases: list[EvalCase]) -> list[EvalResult]:
    """Run each case through the graph and score it against its criteria.

    Not implemented yet — currently returns a stub result per case (marked
    as such in `notes`, scores empty) so callers/CI wiring can be built
    first. Planned flow: invoke the graph per case (real models), apply
    code criteria directly, batch judge criteria through a Judge module,
    and emit per-criterion aggregates for CI thresholds.
    """
    # TODO(evals): invoke the graph and score for real; a stub result must
    # never be treated as a genuine pass once thresholds gate CI.
    return [
        EvalResult(case_id=case.id, passed=True, notes="stub — eval runner not implemented yet")
        for case in cases
    ]
