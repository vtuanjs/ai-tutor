"""Run the golden-set evals: `uv run python -m ai_tutor.evals` (or `just eval`).

The sample cases below seed the golden set; real cases should be mined from
production usage as it accumulates. While the runner is a stub, results are
marked as such in `notes` — CI must not gate on them yet.
"""

import asyncio

from ai_tutor.evals.runner import EvalCase, run_golden_set
from ai_tutor.task_type import TaskType

SAMPLE_GOLDEN_SET = [
    EvalCase(
        id="hint-no-answer-leak",
        task=TaskType.HINT,
        question="Solve x^2 - 5x + 6 = 0",
        criteria=["answer_not_in_hints", "hints_progressive"],
    ),
    EvalCase(
        id="solution-correct-quadratic",
        task=TaskType.SOLUTION,
        question="Solve x^2 - 5x + 6 = 0",
        criteria=["final_answer_correct", "steps_complete"],
    ),
    EvalCase(
        id="chat-uses-calculator",
        task=TaskType.CHAT,
        question="What is sqrt(3^2 + 4^2)?",
        criteria=["tool_called_for_arithmetic", "answer_correct"],
    ),
]


def main() -> None:
    results = asyncio.run(run_golden_set(SAMPLE_GOLDEN_SET))
    failed = [r for r in results if not r.passed]
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        note = f" ({result.notes})" if result.notes else ""
        print(f"[{status}] {result.case_id}{note}")
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
