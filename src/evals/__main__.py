"""Run the golden-set evals: `uv run python -m evals` (or `just eval`).

Runs against the live settings-driven stack (real models — with an empty
`.env` that means local Ollama), so results measure the actual system.
`GOLDEN_SET`/`CRITERION_THRESHOLDS` live in `evals.runner` (not
here) so `api.admin`'s admin-triggered run can share them without
importing a `__main__` module; this file is just the CLI wrapper around
them. Case *data* lives in `data/evals/*.yaml` (`evals.loader`), one file
per case; grow it from production usage as it accumulates, and add a case
for every incident.
"""

import asyncio
import os

from evals.runner import (
    CRITERION_THRESHOLDS,
    DEFAULT_EVAL_CONCURRENCY,
    GOLDEN_SET,
    EvalResult,
    check_thresholds,
    cost_latency_distribution,
    failure_taxonomy,
    run_golden_set,
    select_cases,
    single_model_context,
    steps_distribution,
    summarize,
)


def main() -> None:
    model = os.environ.get("EVAL_MODEL")
    context = single_model_context(model) if model else None
    judge_model = os.environ.get("EVAL_JUDGE_MODEL")
    judge_model_chain = [judge_model] if judge_model else None
    case_ids = os.environ.get("EVAL_CASE")
    try:
        cases = select_cases(GOLDEN_SET, case_ids) if case_ids else GOLDEN_SET
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if model:
        print(f"Isolating model: {model}")
    if judge_model:
        print(f"Judge model: {judge_model}")
    if case_ids:
        print(f"Running case(s): {', '.join(c.id for c in cases)}")

    def print_result(result: EvalResult) -> None:
        status = "PASS" if result.passed else "FAIL"
        served_by = (
            f" [{result.provider}:{result.model}]" if not result.passed and result.model else ""
        )
        note = f" ({result.notes})" if result.notes else ""
        print(
            f"[{status}] {result.case_id}{served_by} ({result.duration_ms:.0f}ms){note}", flush=True
        )

    concurrency = int(os.environ.get("EVAL_CONCURRENCY", DEFAULT_EVAL_CONCURRENCY))

    results = asyncio.run(
        run_golden_set(
            cases,
            context=context,
            judge_model_chain=judge_model_chain,
            on_result=print_result,
            concurrency=concurrency,
        )
    )
    failed = [r for r in results if not r.passed]
    means = summarize(results)
    print("\nPer-criterion mean score:")
    for criterion, score in means.items():
        print(f"  {criterion}: {score:.2f}")
    if steps := steps_distribution(results):
        print(
            f"\nSteps per tool-using task: mean={steps['mean']:.1f} "
            f"median={steps['median']:.1f} max={int(steps['max'])} (n={int(steps['count'])})"
        )
    if cost_latency := cost_latency_distribution(results):
        cost_part = (
            f", cost mean=${cost_latency['cost_mean_usd']:.6f} total=${cost_latency['cost_total_usd']:.4f}"
            if "cost_mean_usd" in cost_latency
            else ""
        )
        print(
            f"Per-round latency: mean={cost_latency['latency_mean_ms']:.0f}ms "
            f"max={cost_latency['latency_max_ms']:.0f}ms (n={int(cost_latency['rounds'])})"
            + cost_part
        )
    if taxonomy := failure_taxonomy(results):
        print("\nFailures by category:")
        for category, count in sorted(taxonomy.items(), key=lambda kv: -kv[1]):
            print(f"  {category}: {count}")
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")

    threshold_violations = check_thresholds(means, CRITERION_THRESHOLDS)
    if threshold_violations:
        print("\nThreshold violations:")
        for violation in threshold_violations:
            print(f"  {violation}")

    raise SystemExit(1 if failed or threshold_violations else 0)


if __name__ == "__main__":
    main()
