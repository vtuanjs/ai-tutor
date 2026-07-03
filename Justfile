set dotenv-load := true

default:
    @just --list

# Install/sync everything: mise-managed tools + Python deps
init:
    mise install
    uv sync

# Start postgres (checkpointer/app storage)
up:
    docker compose up -d

# Stop postgres
down:
    docker compose down

# Start the local ollama server and pull the given model(s) (space-separated)
ollama-up models="qwen3:0.6b":
    #!/usr/bin/env bash
    set -euo pipefail
    mise exec -- ollama serve &
    trap 'kill $!' EXIT
    sleep 2
    for model in {{models}}; do
        mise exec -- ollama pull "$model"
    done
    wait

# Stop the local ollama server
ollama-down:
    pkill -f "ollama serve" || true

# Run the LangGraph dev server (graph API + Studio + FastAPI app)
dev:
    uv run langgraph dev

# Run just the FastAPI app
up:
    uv run uvicorn ai_tutor.api.app:app --reload

# Run the test suite
test:
    uv run pytest

# Lint the codebase
lint:
    uv run ruff check .

# Auto-fix lint issues and format
fmt:
    uv run ruff check --fix .
    uv run ruff format .
