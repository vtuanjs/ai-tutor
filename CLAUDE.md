# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules & skills

Binding rules for Python changes live in `.claude/rules/` (path-scoped to `*.py`):

- @.claude/rules/architecture.md — layer boundaries, import direction, routing-is-config
- @.claude/rules/style-and-tests.md — style conventions, stubbing patterns, definition of done

Project skills in `.claude/skills/` cover the recurring workflows — invoke them instead of improvising: `add-capability` (new tutor feature end-to-end), `add-tool` (new model-invokable tool), `add-provider-model` (chains/tiers/providers), `qa` (full quality gate).

## What this is

Multi-agent AI tutor backend built on **LangGraph**, with a **multi-provider AI gateway** (circuit breaker + fallback chains). Ollama (local, no key) is primary for every task that has a configured tier (`chat`/`hint`/`solution`); OpenAI, Anthropic, Google, and Alibaba (DashScope/Qwen) are cloud fallbacks if the local model is unreachable or fails, and are also the primary chain for any task with no tier of its own (`Settings.default_model_chain`).

## Commands

Tools (Python, Node, ollama, just) are managed with [mise](https://mise.jdx.dev/). All commands are defined in the `Justfile` — run `just` to list them.

```bash
just init                  # mise install + uv sync + npm install (web/)
just dev                   # LangGraph dev server (graph API + Studio + custom FastAPI app)
just start                 # just the FastAPI app (uvicorn, --reload) — serves web/dist if built
just web-dev                # Vite dev server for the web UI (hot reload, proxies API calls to :2024)
just web-build              # build the web UI into web/dist
just web-test                # Playwright browser tests for the web UI (all backend calls mocked)
just test                  # uv run pytest
just eval                  # golden-set evals against the live stack (real models; empty .env = local Ollama)
just lint                  # uv run ruff check .
just fmt                   # ruff check --fix + ruff format
just up / just down        # postgres via docker compose (checkpointing + user accounts)
just db-migrate             # apply pending Alembic migrations (user accounts, chat thread ownership)
just db-makemigration message="..."  # autogenerate a migration from storages.postgres.models changes
just seed / just seed-down   # apply/roll back seed data (db/seed/*.sql) via goose
just db-makeseed name="..."   # scaffold a new sequential seed file in db/seed/
just ollama-up / ollama-down  # local ollama server (native via mise, not docker)
```

For frontend work, run `just dev` and `just web-dev` side by side — the Vite server serves the app with hot reload on its own port and proxies `/health` and `/tutor/*` to `just dev`'s FastAPI mount on :2024 (`just dev` never serves the built UI at `/`, even if `web/dist` exists — it keeps `/` free for LangGraph Studio's own API routes). For a production-style check, `just web-build` then `just start` serves the built app directly from FastAPI at `/`.

`just web-test` runs the Playwright suite in `web/browser-test/` — every backend call is mocked (`web/browser-test/fixtures/mocks.js`), so it never needs the FastAPI app or a model running; Playwright starts/reuses the Vite dev server itself (`web/playwright.config.js`). Add new UI behavior with a spec here rather than relying on manual browser checks.

Run a single test: `uv run pytest tests/test_gateway.py::test_name -v`

Tests stub LLM calls — no API keys are needed to run the suite. Auth/DB-backed tests run against an in-memory SQLite engine (`tests/conftest.py`), never a real Postgres, so `just test` needs neither `just up` nor `just db-migrate`. Tests cover the circuit breaker state machine (`test_circuit_breaker.py`), gateway fallback/retry/skip logic (`test_gateway.py`), the gateway's stub hooks (`test_gateway_hooks.py`), graph routing (`test_graph.py`), guardrails (`test_guardrails.py`), the eval runner and judge (`test_evals.py`), each tool domain (`test_math_tools.py`, `test_text_tools.py`, `test_measurement_tools.py`, `test_quant_tools.py`, `test_datetime_tools.py`, `test_physics_tools.py`), the tool-group agent (`test_group_agent.py`, `test_tool_groups.py`), the flow's tool loop (`test_tool_loop.py`), auth (`test_auth.py`), and the API layer including chat-thread ownership (`test_app.py`).

## Architecture

```
FastAPI (src/ai_tutor/api/app.py)  ← REST + SSE streaming
        │            ├── Middlewares (src/middlewares/)  ← request-id, logging context
        │            └── Auth (src/auth/)                ← register/login/me, get_current_user
        │
LangGraph graph (src/ai_tutor/agents/ai_tutor/graph.py)  ← command router
        │
Flows (agents/ai_tutor/flows/)  ← multi-step LLM orchestration + bounded tool loop
        │                ├── Modules (src/ai_tutor/modules/)  ← typed single-LLM-call units
        │                └── Tools (src/ai_tutor/tools/)      ← model-invokable capabilities
        │
AI Gateway (src/ai_gateway/)  ← multi-provider, circuit breaker, retry, fallback, model tiers
        │
LLM providers (Ollama first for known tasks, cloud fallback; cloud-first default chain for unconfigured tasks)

Storages (src/storages/)  ← Protocol interfaces (UserStore, ChatThreadStore) + Postgres impl; used by auth/ and api/app.py, never by the LLM call path above
```

`src/ai_gateway`, `src/auth`, `src/storages`, and `src/middlewares` are separate top-level packages from `src/ai_tutor` (all declared in `[tool.hatch.build.targets.wheel]` in `pyproject.toml`) — none of them depend on tutor-specific code, so each could be extracted/reused independently. See `.claude/rules/architecture.md` for the enforced import direction between them.

Layer rules:

- **Gateway** (`src/ai_gateway/`) — the only place that talks to provider SDKs (via LangChain `init_chat_model`). Model IDs are `"<provider>:<model>"` strings (e.g. `"openai:gpt-4o-mini"`, `"ollama:qwen3:4b"`). Every call gets: per-provider **circuit breaker** (CLOSED → OPEN → HALF_OPEN), bounded **retry with exponential backoff** for transient errors, and a **fallback chain** across providers. Providers without an API key in `.env` are skipped automatically — with an empty `.env`, the chain falls through to (or, for tier chains, starts at) `ollama:qwen3:4b`, so the whole stack is runnable for free before adding any provider keys. `AIGateway.chat(..., thinking=True, thinking_budget_tokens=...)` opts a call into extended/deliberate reasoning on providers with a known thinking mode (Anthropic, Google Gemini today — see `_thinking_kwargs` in `gateway.py`); models with no such mode ignore the flag. Not wired into any task/tier by default — pass it explicitly per call until routing policy is decided.
- **Model tiers & task weights** — each task (`TaskType`: `chat` | `hint` | `solution`) maps to a weight tier (`ModelTier`: `light` | `standard` | `heavy`) via `TutorSettings.task_weights`; each tier owns its own fallback chain (`Settings.tier_model_chains`), local Ollama first with cloud providers as fallback. A task with no tier of its own falls back to `Settings.default_model_chain` (cloud-first) instead. `ai_gateway.weight_resolver.escalate_for_input_size` bumps a task one tier when its input exceeds `WEIGHT_ESCALATION_CHAR_THRESHOLD`. All env-configurable — routing changes are config, not code.
- **Modules** (`src/ai_tutor/modules/`) — smallest reusable LLM-call unit: a `BaseModule` subclass with typed Pydantic input/output and a `ModuleConfig` (model chain, temperature, system prompt). Modules never call a provider SDK directly, only `AIGateway.chat(...)` — no ad hoc `llm.invoke` anywhere else in the codebase.
- **Tools** (`src/ai_tutor/tools/`) — LangChain `@tool`s the model may request, one package per domain: `math` (`calculate` safe AST arithmetic, `solve_equation`, primality/factorization/gcd-lcm/factorial/fibonacci), `text` (string manipulation + base64/URL encoding), `measurement` (unit conversion + geometry), `quant` (descriptive statistics + finance), `datetime` (calendar arithmetic + current time), `physics` (kinematics/energy/circuits) — ~50 raw tools total. Each domain package has `tools.py` (the raw tools), `agent.py` (its group tool, see below), and `__init__.py` (re-exports both plus `RAW_TOOLS`). All raw and group tools are registered by name in `TOOL_REGISTRY` (the whitelist); which tools each task gets is config (`TutorSettings.task_tools`, env `TASK_TOOLS`). The model only requests calls — execution happens in `TutorFlow`'s tool loop, capped at `MAX_TOOL_ROUNDS`, with tool errors returned to the model as structured strings, never raised. When tools are passed, the gateway narrows the model chain to tool-capable models (`TOOL_INCAPABLE_MODELS`); if none is available the flow degrades to plain chat.
- **Tool groups** (`src/ai_tutor/tools/group_agent.py` + each domain's `agent.py`) — a `ToolGroupAgent` wraps one domain's raw tools behind a single `<domain>_tools_agent` tool with its own bounded Reason→Act→Observe loop and isolated message history (own `AIGateway.chat` calls, own tool-call transcript, never appended to the caller's history). `TutorSettings.task_tools` grants `chat` only the six group tools, not the ~50 raw ones they wrap — so the chat call's prompt carries one small schema per domain instead of every tool in every domain, and only the sub-agent's single-line answer crosses back into the main conversation. This is the fix for tool-schema/transcript bloat as the raw tool count grows; add a new domain by adding a package here and listing its group tool in `ai_tutor.tools.GROUP_TOOLS`.
- **Flows** (`agents/*/flows/`) — compose modules and the tool loop into multi-step orchestration, keeping graph nodes thin. `TutorFlow.chat_reply`/`_execute_tool` carry Langfuse `@observe` spans; `ai_tutor.api.app._langfuse_callbacks()` additionally attaches Langfuse's LangChain `CallbackHandler` to graph invocations (`chat_graph.astream`, `graph.ainvoke`) so every node and tool call is auto-traced. Both are no-ops with no `LANGFUSE_PUBLIC_KEY` set (see `.env.example`).
- **Graph** (`agents/ai_tutor/graph.py`) — a command router: the client sets `routing_command` (`chat` | `hint` | `solution`) and each invocation runs one capability node. With checkpointing (via `langgraph dev`/Platform), thread state persists across calls.
- **Context** (`agents/ai_tutor/context.py`) — runtime-injectable config: model chains, temperatures, and **prompts as config** (tagged `langgraph_type: "prompt"` so they're editable in LangGraph Studio without redeploying).
- **Guardrails** (`src/ai_tutor/guardrails/`) — `Guardrail` ABC + `GuardrailVerdict` + `GUARDRAIL_REGISTRY`; `TutorFlow.chat_reply` runs the configured pipeline on the latest user message before any tokens are spent, granted per task via `TutorSettings.task_guardrails` (env `TASK_GUARDRAILS`). `PIIRedactor` rewrites emails/phones/SSNs/Luhn-valid card numbers to typed numbered placeholders (`<EMAIL_1>`), tuned for precision so pasted math data survives; `PromptInjectionFilter` blocks high-confidence instruction-override/system-prompt-exfiltration phrasings and returns a refusal without calling the model.
- **Storages** (`src/storages/`) — the project's dependency-injection seam for persistence, standalone/extractable like `ai_gateway`. `interface.py` defines `Protocol` contracts (`UserStore`, `ChatThreadStore`) that callers depend on; everything backend-specific lives under `postgres/` — `store.py` (`PostgresUserStore`, `PostgresChatThreadStore`, the only implementation today), `models.py` (`SQLModel` tables `User`, `ChatThreadOwner`, migrated with Alembic via `just db-migrate`/`db-makemigration`), `session.py` (engine/session), and `settings.py` (`StorageSettings`, env `DATABASE_URL`); `providers.py` is the single place a `Protocol` is wired to its concrete backend, as FastAPI `Depends` callables (`get_user_store`, `get_chat_thread_store`) built on top of `storages.postgres.get_session`. Swapping the backend, or substituting a fake for tests, means changing that one file — `auth/` and `api/app.py` only ever import the `Protocol` types and the two provider functions, never `storages.postgres.*` or a raw session. A second backend would be a sibling package next to `postgres/`, never touching `interface.py`.
- **Seed data** (`db/seed/`) — versioned `.sql` files applied with [goose](https://github.com/pressly/goose) (`just seed`/`just seed-down`/`just db-makeseed`), tracked in its own `goose_seed_revisions` table, deliberately kept out of Alembic's `alembic_version` tracking (`alembic/env.py`'s `include_object` filter excludes that table from autogenerate) — schema is Alembic's job, seed data is goose's, same split as the bazel monorepo's `apps/*/sql/seed`. `auth.security`'s password `CryptContext` accepts both `argon2` (the app's own `hash_password`) and `bcrypt`, so seed files can hash inline with pgcrypto's `crypt(password, gen_salt('bf'))` instead of embedding a precomputed hash — see `db/seed/00001_demo_user.sql`.
- **Auth** (`src/auth/`) — a cross-cutting concern the API layer depends on directly, same shape as guardrails; standalone/extractable like `ai_gateway`, depends only on `storages`'s `Protocol` types. Passwords hashed with `passlib`'s argon2 backend (`security.py`, pure functions). `POST /auth/login` mints a short-lived JWT access token (PyJWT) returned in the body, plus a long-lived refresh token set as an HttpOnly `Set-Cookie` scoped to `/auth` — never in a JSON body, so page JS can't read it. `POST /auth/refresh` exchanges that cookie for a new access token and **rotates** the refresh token in the same call (`auth.security.create_refresh_token`/`decode_refresh_token`, `storages.interface.RefreshTokenStore`): the token's `jti` — not the token itself — is persisted in the `RefreshToken` table, and `rotate()` updates that row's `jti`/`expires_at` in place, so a stale (already-rotated or revoked) `jti` never matches a row again and can't be replayed. `POST /auth/logout` revokes the stored row and clears the cookie. `get_current_user` (`auth.dependencies`) is a FastAPI dependency required on every `/tutor/*` route, taking a `UserStore` via `Depends` — access-token verification itself happens ahead of it in `JWTAuthMiddleware`. `ChatThreadOwner` maps a LangGraph `thread_id` to the user who started it — the checkpointer itself has no notion of ownership — so `/tutor/chat/threads*` can scope listing/reading to the caller (404, not 403, on someone else's thread, so existence isn't leaked). Config in `AuthSettings` (`src/auth/settings.py`): `JWT_SECRET_KEY` (dev default is public — override outside a laptop), `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`, `JWT_REFRESH_TOKEN_EXPIRE_MINUTES`, `REFRESH_COOKIE_NAME`, `SECURE_COOKIES` (must be `false` for local plain-http dev — browsers drop `Secure` cookies over HTTP). The web UI (`web/`) implements this flow: `web/src/lib/auth.js` holds the access token (memory + `localStorage`, so a tab survives a reload) and exposes login/logout/session state via a tiny external store consumed through `web/src/hooks/useAuth.js`; `web/src/lib/api.js` is the authenticated client for `/tutor/*`, attaching the bearer token and retrying exactly once through a refresh on a 401 before forcing a re-login. `web/src/components/common/RequireAuth.jsx` is the route guard, `web/src/app/login/` is the login page, and `web/src/App.jsx` boots the session (`initAuth()`) before rendering routes.
- **Middlewares** (`src/middlewares/`) — Starlette/FastAPI middleware, split out so it isn't tangled into the API layer. `RequestIDMiddleware` stamps/echoes `X-Request-ID`; `RequestContextFilter` + `thread_id_var`/`request_id_var`/`user_id_var` (context vars) carry those ids into every log line via `ai_tutor.api.app`'s logging setup, however deep in the gateway/flow/tool stack the log call happens. Every authenticated `/tutor/*` route sets `user_id_var` from `current_user.id` right after `get_current_user` resolves it, and passes the same id to Langfuse via `propagate_attributes(user_id=...)` so traces and log lines can be correlated per user.
- **Evals** (`src/ai_tutor/evals/`) — golden-set runner: `EvalCase`s run through the live flows and score against named criteria — deterministic code checks where ground truth allows (`answer_correct`, `answer_not_in_hints`, `tool_was_called`, `blocked_by_guardrail`) and `JudgeModule` (`src/ai_tutor/modules/judge.py`, LLM-as-judge, one criterion per call, reasoning-before-verdict) for qualities code can't decide (`hints_progressive`, `steps_complete`, `stays_on_topic`, ...). The judge routes like any task (`TaskType.JUDGE` → STANDARD tier; point it at a different model family than the one under evaluation to dodge self-preference bias). `just eval` runs the seed set in `evals/__main__.py` against real models; `summarize` yields per-criterion means for future CI thresholds. Fail-safe: run errors, judge failures, and unknown criteria are failed results, never silent passes.

### Stub layers (wired in, bodies are safe no-ops/passthroughs)

These layers are already integrated into the call paths, but their bodies are placeholders that never raise — they return the original input or a neutral value, so today they change nothing at runtime. Each stub body carries a `TODO(<layer>)` marker; the file docstring states the implementation plan.

- **Caching** (`src/ai_gateway/cache.py`) — `ChatCache` protocol; `AIGateway.chat` consults the cache before the fallback loop and populates it on success (plain text calls only — never schema/tool calls). Default `NullCache` always misses; `SemanticCache` is the placeholder backend.
- **Tracing** (`src/ai_gateway/tracing.py`) — `GatewayTracer` protocol + `CallEvent`; the gateway emits start/attempt/end events around the fallback loop (with latency and outcome per model). Default `NullTracer`; a Langfuse exporter is the planned backend (Langfuse is already the project's tracing tool — see below — this stub is specifically about per-provider-attempt detail the generic LangGraph callback trace doesn't carry).
- **Memory** (`src/ai_tutor/agents/ai_tutor/memory.py`) — `condense_history`; `chat_reply` calls it before prompt building and injects the rolling summary as a system message. Currently returns history unchanged.

When implementing one: keep the contract, replace the stub body with behavior + tests (passthrough behavior is already covered in `test_gateway_hooks.py`), and move its bullet out of this section (guardrails already graduated this way — see the layer rules above).

### Adding a provider

1. `uv sync --extra anthropic` (or `--extra google`) — not needed for providers that ride an existing LangChain integration, like Alibaba's DashScope, which speaks the OpenAI wire format and reuses `langchain-openai`
2. Set the API key in `.env`
3. Add `"<provider>:<model>"` to `DEFAULT_MODEL_CHAIN` (or a per-capability chain in `TutorContext`)

### Adding a capability

1. New `Module` in `src/ai_tutor/modules/` (typed input/output + default prompt)
2. Call it from `TutorFlow` (or a new flow)
3. Add a node + `RoutingCommand` in `graph.py`/`state.py`, expose in `api/app.py`
4. Register the task in `TaskType` and give it a weight in `TutorSettings.task_weights` (and tools in `task_tools` if it needs any)

### Adding a tool

1. Define it with `@tool` in the right domain's `tools.py` (`src/ai_tutor/tools/<domain>/tools.py`; new domain → new package with `tools.py` + `agent.py` + `__init__.py`) — the docstring is the selection prompt: say exactly when to use it; validate args, return error *strings* (never raise)
2. Add it to that domain's `agent.py` tool list (so its `<domain>_tools_agent` sub-agent can call it) and to `RAW_TOOLS`/`__all__` in the domain's `__init__.py`
3. It's picked up automatically in `TOOL_REGISTRY` (`src/ai_tutor/tools/__init__.py`) via the domain's `RAW_TOOLS` — no registry edit needed for tools in an existing domain
4. Tasks are granted the domain's *group* tool, not raw tools directly — see `TutorSettings.task_tools` (or env `TASK_TOOLS='{"chat": ["math_tools_agent"]}'`)

## Endpoints

- `GET /` — web UI: React + [Ant Design](https://ant.design/) app in `web/` (source in `web/src/`, built to `web/dist/` via `just web-build`, served by FastAPI's catch-all static mount). Client-routed (`react-router-dom`) with a login page at `/login` gating everything else via `RequireAuth`; each capability lives under `web/src/app/<feature>/` as `page.jsx` + `_logic/` (hooks, state, API calls) + `_ui/` (presentational components), with `web/src/lib/` (`auth.js`, `api.js`, `http.js`) and `web/src/components/common/` shared across features. Chat with token streaming, a thread sidebar, Markdown/LaTeX rendering (marked + KaTeX), hints, worked solutions, circuit-state health badge
- `GET /health` — liveness + circuit breaker state per provider
- `POST /auth/register` — `{"email": "...", "password": "..."}` → created user (409 if the email is taken)
- `POST /auth/login` — `{"email": "...", "password": "..."}` → `{"access_token": "...", "token_type": "bearer"}` (401 on bad credentials), plus an HttpOnly refresh-token cookie (scoped to `/auth`); send the access token back as `Authorization: Bearer <token>` on every request below
- `POST /auth/refresh` — no body; reads the refresh-token cookie → new `{"access_token": "...", "token_type": "bearer"}` and a rotated refresh-token cookie (401 if missing/expired/revoked)
- `POST /auth/logout` — no body; revokes the refresh token and clears its cookie → 204
- `GET /auth/me` — the authenticated user
- `POST /tutor/hints` — *(auth required)* `{"question": "...", "student_attempt": "..."}` → progressive hints (no answer)
- `POST /tutor/solution` — *(auth required)* `{"question": "..."}` → overview, steps, final answer
- `POST /tutor/chat/stream` — *(auth required)* `{"message": "...", "thread_id": "..."}` → SSE stream (`thread`/`token`/`done`/`error` events); `thread_id` is optional, generated and returned via the `thread` event on the first turn, then reused by the client for follow-ups. Backed by `chat_graph`, a checkpointed compilation of the graph with a Postgres-backed checkpointer (`langgraph-checkpoint-postgres`, wired up in `ai_tutor.api.app`'s `lifespan` — table setup runs automatically on startup), so history survives process restarts. Needs `just up` (and `CHECKPOINT_DATABASE_URL` if not using the default local Postgres). A passed-in `thread_id` owned by another user 403s.
- `GET /tutor/chat/threads` — *(auth required)* list chat threads owned by the caller (id, title from first message, last-updated) for the sidebar, newest first
- `GET /tutor/chat/threads/{thread_id}` — *(auth required)* full message history for a thread, to restore and continue it (404 if it doesn't exist or isn't owned by the caller)
