---
name: add-tool
description: Add a new model-invokable tool (function calling) to the tutor. Use when asked to add a tool, calculator, lookup, or any capability the LLM should be able to call during chat.
---

# Add a tool

Tools are the model's permission boundary: the model *requests*, the flow's bounded loop *executes*, `TOOL_REGISTRY` is the whitelist. Reference implementation: `src/ai_tutor/tools/math_tools.py`.

## Authoring rules (non-negotiable)

- **The docstring is the selection prompt.** State exactly *when* to use the tool, what it supports, and give one worked example (`"sqrt(3**2 + 4**2)" -> "5"`). Vague descriptions cause wrong tool selection.
- **Typed, constrained parameters.** Plain typed args on the `@tool` function; prefer enums/floats over free strings where possible.
- **Never raise.** Validate args and return structured error *strings* (`"Error: ..."`) the model can react to. A raised exception is a bug (the loop catches it, but as a last resort).
- **Never execute model-supplied code.** No `eval`/`exec`/shell/SQL built from arguments. If interpreting an expression, whitelist an AST like `calculate` does.
- **Bounded compute.** Guard anything a hostile argument could blow up (see `_MAX_POW_EXPONENT`).
- Few, well-scoped tools beat many overlapping ones — extend an existing tool before adding a near-duplicate.

## Steps

1. Write the `@tool` function in `src/ai_tutor/tools/` (new file per domain, e.g. `string_tools.py`; math goes in `math_tools.py`).
2. Register it in `TOOL_REGISTRY` in `src/ai_tutor/tools/__init__.py` and add to `__all__`.
3. Grant it to tasks in `TutorSettings.task_tools` (`src/ai_tutor/settings.py`). Default: chat only.
4. If a chain's models can't tool-call, that's already handled (`TOOL_INCAPABLE_MODELS` + graceful degradation) — don't special-case it.
5. Tests in `tests/test_tools.py`: happy paths (parametrized), every error branch as a returned `"Error: ..."` string, and hostile input rejected. Add a registry assertion.
6. Update the Tools bullet in `CLAUDE.md`/`README.md` if the tool set meaningfully changed.

## Gate

`uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
