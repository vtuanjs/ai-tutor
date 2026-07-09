---
name: trace
description: Look up an OTel trace by session id (or a specific span id) directly in Postgres — session summary, full span waterfall, and scores. Use when debugging a request/thread from its trace/session id, or investigating a `router_degraded`/`tool_compliance` score, cost spike, or error span.
---

# Trace lookup

A "trace" here is a `trace_sessions` row (ADR 0008) — one per graph invocation (chat turn / hint / solution / eval case). Its id is what `/admin`'s Sessions/Tracing tabs call the session id, and what `observability.otel.open_session` returns. Everything hangs off it: `trace_spans` (the waterfall — `GATEWAY_CALL`/`MODEL_ATTEMPT`/`FLOW_METHOD`/`TOOL`/`CACHE_HIT`) and `trace_scores` (`cost_usd`, `tool_compliance`, `router_degraded`, eval criteria). Schema: `src/storages/postgres/models.py` (`TraceSession`/`TraceSpan`/`TraceScore`); read contract: `src/storages/interface.py`'s `SessionStore`/`TraceStore`.

## Prerequisites

Postgres running with the schema migrated: `just up && just db-migrate`. Connection string defaults to `postgresql://ai_tutor:ai_tutor@localhost:5433/ai_tutor` (`DATABASE_URL` in `.env` overrides — strip the `+asyncpg` driver suffix for `psql`).

## Look up by session id (trace id)

```bash
DB="${DATABASE_URL:-postgresql://ai_tutor:ai_tutor@localhost:5433/ai_tutor}"
DSN="postgres://${DB#*://}"
DSN="${DSN/+asyncpg/}"
SESSION_ID="<paste id>"

# Session summary
psql "$DSN" -c "SELECT id, kind, user_id, thread_id, request_id, eval_run_id, total_cost_usd, total_tokens, span_count, started_at, ended_at FROM trace_sessions WHERE id = '$SESSION_ID';"

# Span waterfall, parent-first
psql "$DSN" -c "SELECT id, parent_id, name, kind, model_id, provider, outcome, input_tokens, output_tokens, cost_usd, duration_ms, error FROM trace_spans WHERE session_id = '$SESSION_ID' ORDER BY id;"

# Scores attached to the session (or a specific span within it)
psql "$DSN" -c "SELECT id, span_id, name, data_type, value_num, value_str, comment, created_at FROM trace_scores WHERE session_id = '$SESSION_ID' ORDER BY created_at;"
```

If the app is running (`just dev`) and you have an admin bearer token, the equivalent is `GET /admin/sessions/{session_id}` (returns session + spans + scores in one JSON body, same data `_with_aggregate` overlays with live-computed totals) — prefer psql for ad hoc debugging, the endpoint when scripting against a live server.

## Look up by span id

Spans use OTel's own span-id space (16 hex chars), not `uuid7()` — `parent_id` on a child row resolves directly against a parent row's `id` within the same session, no join key needed.

```bash
psql "$DSN" -c "SELECT * FROM trace_spans WHERE id = '<span_id>';"
```

Once you have that row's `session_id`, run the session-id lookup above to see it in context (siblings, parent chain, session-level scores).

## Reading the result

- `outcome` on a span is `success | failure | skipped_circuit_open` — `failure`/`skipped_circuit_open` plus a non-null `error` (already PII-redacted, never raw prompt/completion text) is where to start on a bug report.
- A `MODEL_ATTEMPT` span carries the `ai_gateway.tracing.CallEvent` fields directly (`model_id`, `provider`, tokens, `cost_usd`, `duration_ms`); `GATEWAY_CALL` is the enclosing orchestration span, `FLOW_METHOD` a `TutorFlow` step, `TOOL` a bounded tool-loop execution, `CACHE_HIT` a reply served without a model attempt.
- `trace_scores.name = 'router_degraded'` (CATEGORICAL, `value_str` = the cause) means Layer 1/2 tool routing broke at the infrastructure level (embedding/DB error, or the router's model chain exhausted) — distinct from a correct "no domain fits" verdict, which emits nothing.
- `trace_scores.name = 'tool_compliance'` (BOOLEAN via `value_num` 1.0/0.0) is judge-free: 1.0 the model called a tool on a confident domain match, 0.0 the escalation fallback was force-invoked instead.
- No rows for a given id: either it hasn't flushed yet (spans are written by fire-and-forget background tasks, `PostgresSpanProcessor`) or `OTEL_TRACING_ENABLED` was unset when the request ran (everything no-ops keyless).
