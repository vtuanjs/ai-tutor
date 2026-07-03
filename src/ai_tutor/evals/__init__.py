"""Evaluation harness — STRUCTURE ONLY, not implemented yet.

Planned (ai.md §5: golden datasets, LLM-as-judge, regression suites in CI):
- Golden set: versioned `EvalCase` files under `evals/golden/` (question,
  command, expected properties — e.g. "hints must not contain the final
  answer"), mined from real usage once there is any.
- Judge: an LLM-as-judge module (built as a normal `BaseModule`, so it gets
  gateway fallback for free) scoring pedagogy-specific criteria:
  hint-leakage (does a hint reveal the answer?), solution correctness,
  step completeness.
- Runner: executes the golden set against the live graph, aggregates
  per-criterion scores, fails CI below thresholds; wired into `just eval`.

Non-goals here: RAG metrics (no retrieval in this app yet). If/when a
retrieval layer lands, RAGAS-style context metrics join this package.
"""

from ai_tutor.evals.runner import EvalCase, EvalResult, run_golden_set

__all__ = ["EvalCase", "EvalResult", "run_golden_set"]
