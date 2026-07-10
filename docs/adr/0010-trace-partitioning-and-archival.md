# 0010 — Daily partitioning + archive-then-drop for `trace_spans`/`trace_scores`

## Context

`trace_spans`/`trace_scores` (ADR 0008) write one row per finished OTel span/score, unbounded — every model attempt (including fallback retries), every tool call, and every `@observe`d flow method. There was no sampling, TTL, or pruning; row count grows with traffic forever. `TRACE_SAMPLE_RATE` (session-level sampling, drawn once in `observability.otel.open_session`) caps the *rate* of new growth, but does nothing about data already written, and a production deployment still wants bounded table size plus a cold-storage copy of old traces rather than outright loss.

`trace_sessions` is the root table every span/score hangs off, but at ~1 row per graph invocation it's orders of magnitude smaller than `trace_spans`/`trace_scores` and `/admin` lists/filters it without a partition-key predicate — partitioning it buys nothing and would complicate the one thing that references it.

The Postgres image already preloads `pg_partman_bgw` (`local/docker-compose.yml`) but nothing uses it yet.

## Decision

- **Partition `trace_spans` (control `started_at`) and `trace_scores` (control `created_at`) by day**, native Postgres range partitioning managed by `pg_partman`. `trace_sessions` stays a plain table.
- Native partitioning requires the partition key in the primary key, so both tables move from a single-column PK to a composite one: `TraceSpan.id, TraceSpan.started_at` / `TraceScore.id, TraceScore.created_at` (`storages/postgres/models.py`). Collision risk is unchanged in practice — `TraceSpan.id` is already OTel's random 64-bit span id.
- `partman.part_config`: `retention = '30 days'`, **`retention_keep_table = true`**. This is the key safety property: partman's own maintenance never drops data. Past retention, it only *detaches* a partition from the parent (renamed standalone table, no longer receiving inserts or part of partitioned queries) — physically intact until something else deletes it. Tying automatic, unattended `DROP TABLE` to a fixed calendar cutoff would risk data loss the day the archiver has an outage.
- A separate **archiver** (`observability/archive.py`, run via `just archive-traces` on an external daily cron/k8s CronJob — no Celery Beat/pg_cron introduced for this) owns the only destructive step: for each partition past the 30-day cutoff, `COPY ... TO STDOUT WITH CSV HEADER` (raw connection, not the ORM), gzip, upload to RustFS (`RustfsObjectStore.put`, key `trace_archive/<table>/<day>.csv.gz`), **verify** the upload (re-`get`/checksum), and only then `DROP TABLE`. A failed export/verify leaves the partition alone for the next run — worst case is one extra day of undeleted (but never lost) data, never the reverse.
- On successful archive of a day's partitions, the archiver stamps every `TraceSession` whose `started_at` falls in that day with `archived_at`/`archive_key` (new nullable columns). `/admin`'s session detail endpoint checks `archived_at` first and shows the archive pointer instead of querying `trace_spans`/`trace_scores` for rows that no longer exist.
- `pg_partman_bgw`'s in-Postgres background worker (already preloaded, configured via its own GUCs) handles partition *creation* (premake) and the detach step — no new scheduler needed for that half.
- The `CREATE EXTENSION pg_partman`/`partman.create_parent(...)` setup and the composite-PK/partition conversion of two already-existing tables cannot be expressed as a SQLModel diff, so `alembic/versions/` carries one **hand-authored** migration for this — a deliberate, documented exception to "never author a migration by hand" (`.claude/rules/architecture.md`). Everything else (the `TraceSession.archived_at`/`archive_key` columns) is still a normal `--autogenerate` migration from the `models.py` diff.

## Consequences

- Disk isn't reclaimed exactly on the 30-day mark if the archiver stalls — partitions accumulate past retention until it catches up. Accepted trade-off: never destroy trace data on a timer alone.
- A partition past retention but not yet archived is a detached, unmanaged standalone table (`trace_spans_p<day>`) — still queryable directly by name if needed, just outside the partitioned set. Worth a monitoring check later (e.g. alert if a detached partition is older than ~35 days and still unarchived) — not implemented in this change.
- `trace_spans`/`trace_scores` lose their single-column PK; any code doing `select(TraceSpan).where(TraceSpan.id == x)` alone still works (PK lookups don't require every PK column), but a `get_by_id`-style helper that assumed a scalar PK would need updating — none exists today.
- The archive format is CSV+gzip in RustFS, not a second live-queryable store — restoring archived data means downloading and re-importing, not querying it in place. Acceptable for this app's own "old debug traces," revisit if long-term analytics over archived data is ever needed.
