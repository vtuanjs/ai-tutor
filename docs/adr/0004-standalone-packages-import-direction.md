# 0004 — Standalone packages & enforced import direction

## Context

The codebase mixes tutor-specific logic with generic AI/persistence/HTTP/auth machinery. Without a rule, these tangle and none can be reused or tested in isolation.

## Decision

`ai_gateway`, `auth`, `storages`, `middlewares`, `platform_api` are separate top-level wheel-target packages (`pyproject.toml`) that **never** depend on `src/ai_tutor`. Each is independently extractable.

Enforced import direction (see `.claude/rules/architecture.md` — path-scoped `*.py` rules, not advice):

```
api → graph → flows → { modules, tools } → ai_gateway → provider SDKs
```

- Provider SDKs (`init_chat_model`, `llm.invoke`, provider clients) appear **only** inside `ai_gateway`. Everything else routes through `AIGateway.chat(...)`.
- `storages`/`auth`/`platform_api`/`middlewares` never import `ai_tutor`.
- `pkg/` is dependency-free helpers (no third-party, no other src package) — any layer may import it.
- Model *names* never appear above `ai_gateway` — feature code knows only the *task*, resolved to a tier/chain in settings.

## Deliberate exceptions

`ai_gateway` may import three `storages.providers` functions — `get_chat_cache_store`, `get_circuit_breaker_store`, and (Protocol only) the embedding-cache seam — reusing the project's existing Redis/Postgres infra instead of standing up a second persistence layer. No other `ai_gateway`→`storages` import is allowed.

## Consequences

- Swapping a backend or faking one in tests touches only `storages/providers.py` — the single Protocol→backend wiring seam. Call sites depend on `Protocol` types, never concrete `storages.<backend>.*`.
- Every external system (DB, SDK, cache, tracer) is reached through an injected Protocol, never constructed inline at the call site.
