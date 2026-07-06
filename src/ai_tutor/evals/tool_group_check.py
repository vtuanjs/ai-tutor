"""Ad hoc tool-selection stress check for one domain's `ToolGroupAgent`, run
directly against the live model chain (`just check-tool-group`) — separate
from the golden-set runner (`ai_tutor.evals.__main__`), which asserts a
fixed set of curated cases.

Why this exists: the mocked `tests/test_group_agent.py` suite scripts the
gateway's replies, so it can only prove the loop's *control flow* (retries,
error handling, the no-tool-call nudge) — it can't catch a live model
actually picking the wrong tool. That failure mode is invisible until a
real model call is made, and it gets more likely as a group's tools grow
more numerous or its tool descriptions/parameters start to overlap (e.g.
two tools that both mention "concentration"). Run this against any new
tool that could plausibly be confused with an existing one in its group,
repeating the call several times since model behavior is not perfectly
deterministic even at temperature 0.
"""

import argparse
import asyncio
import importlib

from ai_tutor.tools.group_agent import ToolGroupAgent


def _load_agent(domain: str) -> ToolGroupAgent:
    module = importlib.import_module(f"ai_tutor.tools.{domain}.agent")
    return module._AGENT


async def _run_many(agent: ToolGroupAgent, question: str, tries: int) -> list[str]:
    return [await agent.run(question) for _ in range(tries)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", help="Tool group package name, e.g. chemistry, physics")
    parser.add_argument("question", help="Natural-language question for the group's sub-agent")
    parser.add_argument("--expect", default=None, help="Substring the answer must contain to pass")
    parser.add_argument("--tries", type=int, default=5, help="Number of repeated runs (default 5)")
    args = parser.parse_args()

    agent = _load_agent(args.domain)
    results = asyncio.run(_run_many(agent, args.question, args.tries))

    passed = 0
    for i, result in enumerate(results):
        ok = args.expect is None or args.expect in result
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] run {i}: {result[:200]}")

    print(f"\n{passed}/{len(results)} passed")
    if args.expect is not None and passed < len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
