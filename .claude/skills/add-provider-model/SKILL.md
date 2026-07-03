---
name: add-provider-model
description: Add or change an LLM provider or model in the gateway's fallback chains and tier routing. Use when asked to add a provider (e.g. Mistral), add a model, reorder fallbacks, or retune which tier/task uses which model.
---

# Add / change a provider or model

All routing is config + two enums. Never type a raw `"provider:model"` string outside `ai_gateway/settings.py` defaults.

## Add a model (existing provider)

1. Add it to the `Model` enum (`src/ai_gateway/models.py`).
2. If it can't tool-call reliably (tiny local models), add it to `TOOL_INCAPABLE_MODELS`.
3. Place it in chains: `Settings.tier_model_chains` (which tier fits its strength/cost?) and/or `default_model_chain` (`src/ai_gateway/settings.py`). First entry = primary.

## Add a provider

1. Add to the `Provider` enum (`src/ai_gateway/providers.py`).
2. Add its API-key field to `Settings` and map it in `_PROVIDER_KEY_FIELDS` (`src/ai_gateway/gateway.py`). Providers with no key configured are skipped automatically — keep that invariant.
3. Provider-specific client kwargs (like Ollama's `base_url`) go in `AIGateway._client`, nowhere else.
4. Dependencies: add an optional extra in `pyproject.toml` (mirror `[project.optional-dependencies] anthropic/google`), then `uv sync --extra <name>`.
5. Add the key to `.env.example` and the provider to the fallback-order text in `CLAUDE.md`/`README.md`.

## Retune task routing (no code change — say so instead of editing)

- Task strength: `TASK_WEIGHTS='{"solution": "heavy"}'`
- Tier chains: `TIER_MODEL_CHAINS='{"heavy": ["openai:gpt-4o"]}'`
- Bespoke per-task chain: `TASK_MODEL_CHAINS='{"hint": ["ollama:qwen3:0.6b"]}'`
- Escalation threshold: `WEIGHT_ESCALATION_CHAR_THRESHOLD=4000`

## Tests

Chain/fallback behavior is covered by `tests/test_gateway.py` patterns (`FakeClient`, `make_gateway`). Add a case if you introduced new skip/branch logic (e.g. a new credential rule); pure chain reordering needs no new test.

## Gate

`uv run pytest -q && uv run ruff check . && uv run ruff format --check .` — and confirm the empty-`.env` path still falls through to Ollama.
