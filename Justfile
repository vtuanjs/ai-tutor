set dotenv-load := true

default:
    @just --list

# Install/sync everything: mise-managed tools + Python deps + web deps.
# All optional extras are synced together so every provider chain/module is
# importable out of the box, instead of surfacing a missing-package error
# only when a specific provider's model is first reached at runtime.
init:
    mise install
    uv sync --extra huggingface --extra anthropic --extra google --extra mistral --extra cohere
    cd web && npm install

# Start postgres (checkpointer/app storage)
up:
    docker compose -f local/docker-compose.yml up -d

# Stop postgres
down:
    docker compose -f local/docker-compose.yml down

# Build and start the containerized app (backend + web, on top of infra
# above) via the "app" profile in local/docker-compose.yml — a production-
# shaped run (no --reload, separate backend/web images) instead of `just
# dev` running straight off the host checkout.
up-app:
    docker compose -f local/docker-compose.yml --profile app up -d --build

# Stop the containerized app + infra
down-app:
    docker compose -f local/docker-compose.yml --profile app down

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

# Start self-hosted Langfuse v3 for local testing (web UI on :3001) — the
# "langfuse" profile in local/docker-compose.yml, REUSING the postgres/redis/
# rustfs from `just up` (only clickhouse + the Langfuse app containers are
# new). Pulls infra along as dependencies. First boot runs DB/clickhouse
# migrations, so give it ~30-60s. Then set LANGFUSE_BASE_URL/PUBLIC_KEY/
# SECRET_KEY in .env (see .env.example).
langfuse-up:
    #!/usr/bin/env bash
    set -euo pipefail
    # Preflight: Langfuse's web container OOM-kills (exit 137) below ~4 GiB
    # (Colima/Docker Desktop default is 2 GiB). Fail fast with the fix rather
    # than letting it crash-loop. ~3.5 GiB threshold so a `--memory 4` VM
    # (which reports a bit under 4 after kernel reserve) still passes.
    min_bytes=3758096384
    mem=$(docker info --format '{{{{.MemTotal}}' 2>/dev/null || echo 0)
    if [ "${mem:-0}" -lt "$min_bytes" ]; then
        gib=$(awk "BEGIN{printf \"%.1f\", ${mem:-0}/1073741824}")
        echo "✗ Docker VM has only ${gib} GiB — Langfuse's web container will OOM-kill (exit 137)."
        echo "  Give the VM >=4 GiB (6 comfortable), then retry 'just langfuse-up':"
        echo "    Colima:         colima stop && colima start --cpu 4 --memory 6"
        echo "    Docker Desktop: Settings -> Resources -> Memory -> 6 GiB"
        exit 1
    fi
    docker compose -f local/docker-compose.yml --profile langfuse up -d

# Stop ONLY the Langfuse containers (web/worker/clickhouse/s3-init), by name —
# `docker compose down` ignores profiles and would also stop the shared
# postgres/redis/rustfs, which we want left running. `rm -sf` stops + removes
# just these; volumes (the `langfuse` DB, clickhouse data, traces) persist.
langfuse-down:
    docker compose -f local/docker-compose.yml rm -sf clickhouse langfuse-web langfuse-worker langfuse-s3-init

# Run the FastAPI app on :3000 (--reload)
dev:
    uv run uvicorn ai_tutor.api.app:app --reload --port 3000

# Vite dev server for the React+antd web UI on :8000 (hot reload; calls the
# backend on :3000 directly — run `just dev` alongside)
web-dev:
    cd web && npm run dev

# Build the web UI into web/dist (used by CI/local build checks — the "app"
# profile's web image builds it independently, see web/Dockerfile)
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
# Pass model="provider:model" to pin every task to one model with no fallback chain
# (isolating whether that specific model is good/bad, not the fallback chain).
# Pass judge_model="provider:model" to also override the judge's model.
# Pass case="id1,id2" to run only those golden-set case ids instead of the whole set.
# Cases run concurrently (default 5, env EVAL_CONCURRENCY to override).
# LLM_MAX_RETRIES/CIRCUIT_FAILURE_THRESHOLD default to fast-fallback (0 retries,
# open after 1 failure) so a rate-limited/slow model in the chain doesn't burn
# minutes per case before falling through — override either env var to get the
# app's normal production-tuned retry/circuit behavior instead.
eval model="" judge_model="" case="":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-0}" \
        CIRCUIT_FAILURE_THRESHOLD="${CIRCUIT_FAILURE_THRESHOLD:-1}" \
        EVAL_MODEL="{{model}}" EVAL_JUDGE_MODEL="{{judge_model}}" EVAL_CASE="{{case}}" \
        uv run python -m ai_tutor.evals

# Stress-test one domain's tool domain against the live model chain — run
# this whenever you add a tool that could plausibly be confused with an
# existing one in the same domain (see ai_tutor.evals.tool_domain_check).
# Pass expect="substring" to assert the answer, tries="N" to repeat (default 5).
# e.g. just check-tool-domain chemistry "pH of hydrogen ion concentration 1e-3" expect="3"
check-tool-domain domain question expect="" tries="5":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m ai_tutor.evals.tool_domain_check "{{domain}}" "{{question}}" \
        {{ if expect != "" { "--expect=" + expect } else { "" } }} --tries "{{tries}}"

# Rebuild both routing catalogs from the in-code registry/taxonomy: the
# Rebuild the tool-router catalogs + their exemplar retrieval indexes
# (ai_tool_exemplars / ai_tool_domain_exemplars) from the in-code
# registry/taxonomy + TOOL_EXEMPLARS/DOMAIN_EXEMPLARS — embeds each example
# query and upserts, pruning removed tools/domains. Skips re-embedding any
# tool or domain (independently) whose content hash — name/description/schema/
# exemplars — is unchanged since the last sync; no version to bump,
# force="true" rebuilds all. Needs Postgres (just up + db-migrate) + embeddings.
# Runs the embedding model offline (HF_HUB_OFFLINE=1) to skip Hub cache-validation
# round-trips; on a fresh machine that hasn't downloaded the weights yet, force the
# one-time download with `HF_HUB_OFFLINE=0 just sync-tools`.
sync-tools force="false":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m ai_tutor.tools.catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# Rebuild the few-shot example bank (few_shot_examples) from the in-code
# curated examples (ai_tutor.examples.bank.EXAMPLES) — embeds each example's
# question and upserts, pruning removed examples. Skips re-embedding any
# example whose content hash (question + hint/solution output) is unchanged
# since the last sync; force="true" rebuilds all. Needs Postgres
# (just up + db-migrate) + embeddings, same offline-model rationale as
# sync-tools.
sync-examples force="false":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m ai_tutor.examples.catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# List escalations with no tool covering them yet (ai_tutor.tools.escalation.admin).
list-escalations tool_domain="" limit="50":
    uv run python -m ai_tutor.tools.escalation.admin list \
        {{ if tool_domain != "" { "--tool-domain=" + tool_domain } else { "" } }} --limit "{{limit}}"

# Mark an escalation as covered by a real tool now — excludes it from the
# semantic-reuse cache immediately; the row stays as history unless deleted.
promote-escalation id:
    uv run python -m ai_tutor.tools.escalation.admin promote "{{id}}"

# Permanently delete an escalation row.
delete-escalation id:
    uv run python -m ai_tutor.tools.escalation.admin delete "{{id}}"

# Apply this repo's Langfuse monitoring surface (score configs + dashboard
# widgets, defined in ai_tutor.observability.langfuse_monitoring) to the server
# your LANGFUSE_* env vars point at. Idempotent: score configs are matched by
# name, widgets tracked in a local .langfuse-monitoring-state.json (gitignored)
# keyed by server URL. Run it whenever you point at a new/fresh Langfuse. Two
# steps stay manual (pin widget to a dashboard, wire an alert) — it prints them.
langfuse-bootstrap force="false":
    uv run python -m ai_tutor.observability \
        {{ if force =~ "true" { "--force" } else { "" } }}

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

# ─── Secrets (SOPS) ───────────────────────────────────────────────────────────

# Decrypt .env.enc -> .env
decrypt-env:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -f .env.enc ]] || { echo "Error: .env.enc not found"; exit 1; }
    mise exec -- sops --decrypt --input-type dotenv --output-type dotenv .env.enc > .env
    echo "Generated .env"

# Encrypt .env -> .env.enc (uses .sops.yaml for key selection)
encrypt-env:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -f .env ]] || { echo "Error: .env not found"; exit 1; }
    cp .env .env.enc
    mise exec -- sops --encrypt --in-place --input-type dotenv --output-type dotenv .env.enc
    echo "Generated .env.enc"

# Edit .env.enc in $EDITOR and re-decrypt to .env afterwards
edit-env:
    mise exec -- sops --input-type dotenv --output-type dotenv .env.enc
    just decrypt-env

# Re-encrypt .env.enc with the current recipients in .sops.yaml.
# Run this after adding or removing an age key from .sops.yaml.
# Requires a private key that can decrypt the file today.
update-sops-keys:
    mise exec -- sops updatekeys --yes --input-type dotenv .env.enc
