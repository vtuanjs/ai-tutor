set dotenv-load := true

default:
    @just --list

# Install/sync everything: mise-managed tools + Python deps + web deps
init:
    mise install
    uv sync
    cd web && npm install

# Start postgres (checkpointer/app storage)
up:
    docker compose -f local/docker-compose.yml up -d

# Stop postgres
down:
    docker compose -f local/docker-compose.yml down

# Apply pending Alembic migrations (user accounts, chat thread ownership)
db-migrate:
    uv run alembic upgrade head

# Autogenerate a new Alembic migration from model changes in ai_tutor.auth.models
db-makemigration message:
    uv run alembic revision --autogenerate -m "{{message}}"

# Apply pending seed data (db/seed/*.sql) via goose, tracked in its own
# goose_seed_revisions table — independent from Alembic's schema migrations,
# same split as apps/*/sql/seed in the bazel monorepo.
seed:
    #!/usr/bin/env bash
    set -euo pipefail
    url="${DATABASE_URL:-postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5433/ai_tutor}"
    dsn="postgres://${url#*://}"
    [[ "$dsn" == *"?"* ]] || dsn="${dsn}?sslmode=disable"
    GOOSE_TABLE=goose_seed_revisions goose -dir db/seed postgres "$dsn" up

# Roll back the most recently applied seed file
seed-down:
    #!/usr/bin/env bash
    set -euo pipefail
    url="${DATABASE_URL:-postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5433/ai_tutor}"
    dsn="postgres://${url#*://}"
    [[ "$dsn" == *"?"* ]] || dsn="${dsn}?sslmode=disable"
    GOOSE_TABLE=goose_seed_revisions goose -dir db/seed postgres "$dsn" down

# Scaffold a new sequential seed file in db/seed/
db-makeseed name:
    goose -dir db/seed -s create {{name}} sql

# Start the local ollama server in the background and pull the given model(s) (space-separated)
ollama-up models="qwen3:4b":
    #!/usr/bin/env bash
    set -euo pipefail
    mise exec -- ollama serve > /tmp/ollama-serve.log 2>&1 &
    disown
    sleep 2
    for model in {{models}}; do
        mise exec -- ollama pull "$model"
    done

# Stop the local ollama server
ollama-down:
    pkill -f "ollama serve" || true

# Run the LangGraph dev server (graph API + Studio + FastAPI app)
dev:
    uv run langgraph dev --no-browser

# Run just the FastAPI app (serves web/dist if built — run `just web-build` first)
start:
    uv run uvicorn ai_tutor.api.app:app --reload

# Vite dev server for the React+antd web UI (hot reload; proxies /health,
# /tutor to the backend on :8000 — run `just start` or `just dev` alongside)
web-dev:
    cd web && npm run dev

# Build the web UI into web/dist, served by the FastAPI app at "/"
web-build:
    cd web && npm run build

# Browser tests for the web UI (Playwright; all backend calls are mocked —
# no FastAPI app or model needs to be running)
web-test:
    cd web && npx playwright test

# Run the test suite
test:
    uv run pytest

# Run the golden-set evals against the live stack (real models; empty .env = local Ollama)
eval:
    uv run python -m ai_tutor.evals

# Live smoke check: one real gateway call (hits OpenRouter with your .env key —
# costs a fraction of a cent). NOT part of `just test`, which is fully mocked.
llm-smoke message="Reply with exactly: pong":
    #!/usr/bin/env bash
    set -euo pipefail
    uv run python -c "
    import asyncio
    from ai_gateway.gateway import AIGateway
    from ai_gateway.settings import get_settings

    async def main():
        s = get_settings()
        print('base_url =', s.openai_base_url or '(default openai)')
        gw = AIGateway(settings=s)
        out = await gw.chat('{{message}}', model_chain=s.default_model_chain)
        print('model    =', out.response_metadata.get('model_name'))
        print('reply    =', out.content)

    asyncio.run(main())
    "

# Lint the codebase
lint:
    uv run ruff check .

# Auto-fix lint issues and format
fmt:
    uv run ruff check --fix .
    uv run ruff format .
