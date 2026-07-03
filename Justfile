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
    docker compose up -d

# Stop postgres
down:
    docker compose down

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

# Run the golden-set evals (runner is a stub for now — results marked as such)
eval:
    uv run python -m ai_tutor.evals

# Lint the codebase
lint:
    uv run ruff check .

# Auto-fix lint issues and format
fmt:
    uv run ruff check --fix .
    uv run ruff format .
