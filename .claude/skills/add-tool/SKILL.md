---
name: add-tool
description: Add a new model-invokable tool (function calling) to the tutor. Use when asked to add a tool, calculator, lookup, or any capability the LLM should be able to call during chat.
---

# Add a tool

Tools are the model's permission boundary: the model *requests*, the flow's bounded loop *executes*, `TOOL_REGISTRY` is the whitelist. Reference implementation: `src/ai_tutor/tools/math/tools.py`.

Tools live in per-domain packages (`src/ai_tutor/tools/<domain>/`: `math`, `text`, `measurement`, `quant`, `datetime`, `physics`, `chemistry`), each with `tools.py` (raw `@tool`s + the domain's `RAW_TOOLS` list), `agent.py` (a `ToolGroupAgent` built from `RAW_TOOLS`, wrapping them into one `<domain>_tools_agent` tool — see `src/ai_tutor/tools/group_agent.py`), and `__init__.py` (exposes `GROUP_TOOL` + `RAW_TOOLS`). Tasks are normally granted the domain's *group* tool, not raw tools directly, so a chat call's prompt carries one small schema per domain instead of every tool in every domain — see the "Tool groups" bullet in `CLAUDE.md`. (`escalation/` is a deliberate exception to this shape — no raw tools, not a `ToolGroupAgent`; see the "Escalation" bullet in `CLAUDE.md` if you're touching that domain specifically.)

## Authoring rules (non-negotiable)

- **The docstring is the selection prompt.** State exactly *when* to use the tool, what it supports, and give one worked example (`"sqrt(3**2 + 4**2)" -> "5"`). Vague descriptions cause wrong tool selection.
- **Typed, constrained parameters.** Plain typed args on the `@tool` function; prefer enums/floats over free strings where possible.
- **Never raise.** Validate args and return structured error *strings* (`"Error: ..."`) the model can react to. A raised exception is a bug (the loop catches it, but as a last resort).
- **Never execute model-supplied code.** No `eval`/`exec`/shell/SQL built from arguments. If interpreting an expression, whitelist an AST like `calculate` does.
- **Bounded compute.** Guard anything a hostile argument could blow up (see `_MAX_POW_EXPONENT`).
- Few, well-scoped tools beat many overlapping ones — extend an existing tool before adding a near-duplicate.

## Steps

1. Write the `@tool` function in the right domain's `tools.py` (`src/ai_tutor/tools/<domain>/tools.py`). For a genuinely new domain, create `<domain>/tools.py` + `agent.py` + `__init__.py` following an existing domain (e.g. `physics/`), and list its group tool in `GROUP_TOOLS` (`src/ai_tutor/tools/__init__.py`). The group sub-agents run on their own model chain — `ai_gateway.settings.Settings.group_tool_model_chain` (env `GROUP_TOOL_MODEL_CHAIN`).
2. Add it to the domain's `RAW_TOOLS` list in `tools.py` — both `agent.py` (the sub-agent's tool set) and `__init__.py` consume that one list. `TOOL_REGISTRY` picks it up automatically from `RAW_TOOLS` — no registry edit needed for a tool in an existing domain.
3. Grant the domain's *group* tool (not the raw tool) to tasks in `TutorSettings.task_tools` (`src/ai_tutor/settings.py`). Default: chat only. The group tool is the routing taxonomy entry + fallback; the 2-layer router binds the raw tools directly (see the "Tool routing" bullet in `CLAUDE.md`). A new domain also needs a `ToolGroup` member (`src/ai_tutor/tool_names.py`) + a `_CATALOG_DOMAINS` entry and a one-line `TOOL_GROUP_DESCRIPTIONS` (`src/ai_tutor/tools/__init__.py`).
4. Run `just sync-tools` to embed the new/changed tool into the `ai_tools` catalog (needs Postgres + the embedding model). Until then the router can't retrieve it — the flow falls back to the group tool, so it still works, just un-narrowed. CI's mocked suite doesn't need this (it passes raw tool names, which bypass routing).
5. If a chain's models can't tool-call, that's already handled (`MODEL_CAPABILITIES` + graceful degradation) — don't special-case it.
6. Tests in `tests/test_<domain>_tools.py`: happy paths (parametrized), every error branch as a returned `"Error: ..."` string, and hostile input rejected. Add/extend the registry coverage in `tests/test_tool_groups.py` if you added a tool to `RAW_TOOLS`; the group-agent loop itself is covered in `tests/test_group_agent.py`.
7. If the new tool could plausibly be confused with an existing one in the same group (overlapping wording, similar parameters — e.g. two tools that both mention "concentration"), stress-test tool *selection* against the live model chain: `just check-tool-group <domain> "<question>" expect="<substring>"` (`src/ai_tutor/evals/tool_group_check.py`). This is the one thing the mocked test suite can't catch — it scripts the "right" model behavior, so a live model picking the wrong tool never shows up there.
8. Update the Tools/Tool routing/Tool groups bullets in `CLAUDE.md`/`README.md` if the tool set meaningfully changed.

## Gate

`uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
