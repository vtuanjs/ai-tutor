# AI Tutor

Multi-agent AI tutor backend built on **LangGraph**, with a **multi-provider AI gateway** (circuit breaker + fallback chains). OpenAI is the primary provider; Anthropic and Google are optional fallbacks.

## Architecture

```
FastAPI (src/ai_tutor/api/app.py)  ← REST + SSE streaming
        │
LangGraph graph (src/ai_tutor/agents/ai_tutor/graph.py)  ← command router
        │
Flows (agents/ai_tutor/flows/)  ← multi-step LLM orchestration
        │
Modules (src/ai_tutor/modules/)  ← typed single-LLM-call units
        │
AI Gateway (src/ai_tutor/gateway/)  ← multi-provider, circuit breaker, retry, fallback
        │
LLM providers (OpenAI → Anthropic → Google, in fallback order)
```

Layer rules:

- **Gateway** (`gateway/`) — the only place that talks to provider SDKs (via LangChain `init_chat_model`). Model IDs are `"<provider>:<model>"` strings. Every call gets: per-provider **circuit breaker** (CLOSED → OPEN → HALF_OPEN), bounded **retry with exponential backoff** for transient errors, and a **fallback chain** across providers. Providers without an API key in `.env` are skipped automatically.
- **Modules** (`modules/`) — smallest reusable LLM-call unit: a `Module` subclass with typed Pydantic input/output and a `ModuleConfig` (model chain, temperature, system prompt). No ad hoc `llm.invoke` anywhere else.
- **Flows** (`agents/*/flows/`) — compose modules into multi-step orchestration, keeping graph nodes thin.
- **Graph** (`agents/ai_tutor/graph.py`) — a command router: the client sets `routing_command` (`chat` | `hint` | `solution`) and each invocation runs one capability node. With checkpointing (via `langgraph dev`/Platform), thread state persists across calls.
- **Context** (`agents/ai_tutor/context.py`) — runtime-injectable config: model chains, temperatures, and **prompts as config** (tagged `langgraph_type: "prompt"` so they're editable in LangGraph Studio without redeploying).

## Setup

Tools (Python, ollama, just) are managed with [mise](https://mise.jdx.dev/) — see `.mise.toml`. All commands below are also collected in the `Justfile` — run `just` to list them.

```bash
cd ai-tutor
just setup                             # mise install + uv sync
cp .env.example .env                   # then fill in OPENAI_API_KEY (others optional)
```

### Ollama (local LLM)

Installed and run natively via mise instead of Docker, so it isn't capped by the Docker VM's resource limits.

```bash
just ollama-serve &      # start the local model server
just ollama-pull         # one-time model download (default: qwen3:0.6b)
```

- **ollama** (`:11434`) — local model server, registered as the `ollama` provider. It needs no API key, so with an empty `.env` the gateway automatically falls through to `ollama:qwen3:0.6b` — you can develop and test the whole stack for free before adding any provider keys.

### Infrastructure (docker compose)

```bash
just up   # postgres only (just down to stop)
```

- **postgres** (`:5433`) — LangGraph checkpointer / app storage for self-hosted deployments (`langgraph dev` uses in-memory checkpointing and doesn't need it).

## Run

```bash
just dev    # LangGraph dev server (graph API + Studio + custom FastAPI app)
just serve  # or just the FastAPI app
```

Endpoints:

- `GET /` — web UI (`web/`): chat with token streaming, hints, worked solutions, circuit-state health badge
- `GET /health` — liveness + circuit breaker state per provider
- `POST /tutor/hints` — `{"question": "...", "student_attempt": "..."}` → progressive hints (no answer)
- `POST /tutor/solution` — `{"question": "..."}` → overview, steps, final answer
- `POST /tutor/chat/stream` — `{"message": "..."}` → SSE token stream

## Test

```bash
just test
```

Tests cover the circuit breaker state machine, gateway fallback/retry/skip logic, and graph routing (LLM calls stubbed — no API keys needed).

## Adding a provider

1. `uv sync --extra anthropic` (or `--extra google`)
2. Set the API key in `.env`
3. Add `"<provider>:<model>"` to `DEFAULT_MODEL_CHAIN` (or a per-capability chain in `TutorContext`)

## Adding a capability

1. New `Module` in `modules/` (typed input/output + default prompt)
2. Call it from `TutorFlow` (or a new flow)
3. Add a node + `RoutingCommand` in `graph.py`/`state.py`, expose in `api/app.py`
