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

# Start the local ollama server in the background and pull the given model(s) (space-separated)
ollama-up models="qwen3:0.6b":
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
    uv run langgraph dev

# Run just the FastAPI app
start:
    uv run uvicorn ai_tutor.api.app:app --reload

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
