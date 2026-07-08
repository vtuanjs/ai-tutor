"""CLI entry: `uv run python -m ai_tutor.observability` (via `just
langfuse-bootstrap`). Applies the repo's Langfuse monitoring surface
(`langfuse_monitoring`) to the server the `LANGFUSE_*` env vars point at, then
prints the two steps the public API can't automate."""

import argparse

from ai_tutor.observability.langfuse_monitoring import apply


def main() -> None:
    parser = argparse.ArgumentParser(prog="ai_tutor.observability")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate widgets even if the local state file already tracks them for this server.",
    )
    args = parser.parse_args()

    result = apply(force=args.force)

    print(f"Target project: {result.project_name} ({result.project_id})")
    for name in result.created_score_configs:
        print(f"  + score config created: {name}")
    for name in result.skipped_score_configs:
        print(f"  = score config exists:  {name}")
    for w in result.created_widgets:
        print(f"  + widget created: {w['name']}  {w['url'] or w['id']}")
    for name in result.skipped_widgets:
        print(f"  = widget tracked: {name} (use --force to recreate)")
    for name in result.created_evaluators:
        print(f"  + evaluator created: {name}")
    for name in result.skipped_evaluators:
        print(f"  = evaluator exists:  {name}")
    for name in result.created_evaluation_rules:
        print(f"  + evaluation rule created: {name}")
    for name in result.skipped_evaluation_rules:
        print(f"  = evaluation rule exists:  {name}")

    if result.created_widgets:
        print(
            "\nTwo manual UI steps remain (the public API can't do them):\n"
            "  1. Drop each new widget onto a dashboard grid (Dashboards -> Edit -> Add widget).\n"
            "  2. Wire an alert, e.g. count of router_degraded > 0 over 1h -> page."
        )


if __name__ == "__main__":
    main()
