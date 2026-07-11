"""Archives `pg_partman`-managed daily partitions of `trace_spans`/
`trace_scores` (ADR 0010) once they're older than `TRACE_ARCHIVE_RETENTION_DAYS`
(default 30): export to Parquet (via DuckDB, converting from Postgres's own
CSV `COPY` output), upload to RustFS, verify the upload, and only then
`DROP TABLE` the partition. `pg_partman`'s own retention
(`retention_keep_table = true`) never drops data — this module owns the
only destructive step, and only takes it once an upload is confirmed. A day
whose partitions have already been dropped by a prior run simply doesn't
show up in `_eligible_days` again, so re-running this module is idempotent;
a day where the upload/verify failed is left alone (partition intact) for
the next run to retry, and no `TraceSession` row is stamped archived for it.
Parquet (not CSV+gzip) is the format so `observability.archive_query` can
read a session's rows back out of the archive with DuckDB, filtered by
`session_id`, without decompressing/scanning the whole day by hand.

Standalone, same rule as `observability.otel`: no tutor-domain import,
depends only on `storages` (`SessionStore`, `ObjectStore`). Talks to
Postgres over a raw `asyncpg` connection rather than the ORM — `COPY ... TO
STDOUT` has no SQLAlchemy Core equivalent, and `DROP TABLE <partition>` is
DDL against a table with no `models.py` counterpart of its own.

Run via `just archive-traces` (`python -m observability.archive`), on an
external daily cron/k8s CronJob — no Celery Beat/pg_cron introduced for
this one job.
"""

import hashlib
import io
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import asyncpg
import duckdb

from pkg.utils import naive_utcnow
from storages.interface import ObjectStore
from storages.postgres.settings import get_storage_settings
from storages.providers import get_object_store, get_session_store

logger = logging.getLogger(__name__)

_RETENTION_ENV = "TRACE_ARCHIVE_RETENTION_DAYS"
_DEFAULT_RETENTION_DAYS = 30
_ARCHIVE_PREFIX = "trace_archive"
_PARTITION_TABLES = ("trace_spans", "trace_scores")
_DAY_SUFFIX = re.compile(r"^p(\d{8})$")


def archive_object_key(table: str, day: date) -> str:
    """The RustFS key one day's Parquet export for `table` lives at —
    shared with `observability.archive_query` so the read-back path stays
    in lockstep with what this module actually writes."""
    return f"{_ARCHIVE_PREFIX}/{table}/{day.isoformat()}.parquet"


def _retention_days() -> int:
    raw = os.environ.get(_RETENTION_ENV)
    if raw is None:
        return _DEFAULT_RETENTION_DAYS
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_RETENTION_DAYS


def _asyncpg_dsn() -> str:
    # `database_url` is a SQLAlchemy URL (`postgresql+asyncpg://...`);
    # asyncpg's own `connect()` wants the driver suffix stripped.
    return get_storage_settings().database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


@dataclass
class DayArchiveResult:
    day: date
    archived_tables: list[str] = field(default_factory=list)
    stamped_sessions: int = 0
    failed: bool = False


async def _eligible_days(conn: asyncpg.Connection, cutoff: date) -> list[date]:
    """Every day, across both partitioned tables, with a partition still
    physically present and older than `cutoff` — regardless of whether
    `pg_partman` has already detached it (detach vs. drop doesn't matter
    here, both leave the table queryable by name)."""
    days: set[date] = set()
    for base in _PARTITION_TABLES:
        rows = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename LIKE $1",
            f"{base}\\_p%",
        )
        for row in rows:
            match = _DAY_SUFFIX.match(row["tablename"].removeprefix(f"{base}_"))
            if not match:
                continue
            day = datetime.strptime(match.group(1), "%Y%m%d").date()
            if day < cutoff:
                days.add(day)
    return sorted(days)


async def _export_partition(conn: asyncpg.Connection, table: str) -> bytes | None:
    """`None` if the partition doesn't exist for this day (a table can go a
    day with no rows written to it at all). Postgres's `COPY` only speaks
    CSV, so the row bytes are staged to a temp CSV file and re-encoded to
    Parquet by DuckDB (`all_varchar=true` — the archive is read back by
    `archive_query` and reshaped into typed API models there; keeping every
    column a string here avoids DuckDB's CSV type-sniffing disagreeing with
    the Postgres schema)."""
    exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"public.{table}")
    if not exists:
        return None
    buf = io.BytesIO()
    await conn.copy_from_query(f"SELECT * FROM {table}", output=buf, format="csv", header=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "export.csv"
        parquet_path = Path(tmpdir) / "export.parquet"
        csv_path.write_bytes(buf.getvalue())
        duckdb.sql(
            f"COPY (SELECT * FROM read_csv_auto('{csv_path}', header=true, all_varchar=true)) "
            f"TO '{parquet_path}' (FORMAT PARQUET)"
        )
        return parquet_path.read_bytes()


async def _archive_day(
    conn: asyncpg.Connection, object_store: ObjectStore, day: date
) -> DayArchiveResult:
    result = DayArchiveResult(day=day)
    all_verified = True

    for base in _PARTITION_TABLES:
        table = f"{base}_p{day:%Y%m%d}"
        assert re.fullmatch(
            rf"{re.escape(base)}_p\d{{8}}", table
        )  # built only from `day`/`base` above

        payload = await _export_partition(conn, table)
        if payload is None:
            continue

        key = archive_object_key(base, day)
        try:
            await object_store.put(key, payload, content_type="application/vnd.apache.parquet")
            downloaded, _ = await object_store.get(key)
            if hashlib.sha256(downloaded).digest() != hashlib.sha256(payload).digest():
                raise ValueError("uploaded object does not match the exported bytes")
        except Exception:
            logger.exception(
                "trace archive upload/verify failed for %s — leaving partition in place", table
            )
            all_verified = False
            continue

        await conn.execute(f"DROP TABLE {table}")
        result.archived_tables.append(table)

    if not all_verified:
        # Something for this day is still un-archived — never stamp
        # sessions archived while any of their spans/scores might still be
        # dropped incorrectly-early on a later, unrelated run.
        result.failed = True
        return result

    day_start = datetime.combine(day, datetime.min.time())
    day_end = day_start + timedelta(days=1)
    async with get_session_store() as store:
        result.stamped_sessions = await store.stamp_archived(
            started_after=day_start,
            started_before=day_end,
            archive_key=f"{_ARCHIVE_PREFIX}/{day.isoformat()}",
            archived_at=naive_utcnow(),
        )
    return result


async def archive_old_traces() -> list[DayArchiveResult]:
    cutoff = naive_utcnow().date() - timedelta(days=_retention_days())
    object_store = await get_object_store()
    conn = await asyncpg.connect(_asyncpg_dsn())
    try:
        days = await _eligible_days(conn, cutoff)
        results = []
        for day in days:
            result = await _archive_day(conn, object_store, day)
            results.append(result)
            logger.info(
                "trace archive: day=%s archived_tables=%s stamped_sessions=%d",
                day,
                result.archived_tables,
                result.stamped_sessions,
            )
        return results
    finally:
        await conn.close()


def main() -> None:
    import asyncio

    logging.basicConfig(level=logging.INFO)
    results = asyncio.run(archive_old_traces())
    failed = [r for r in results if r.failed]
    print(f"processed {len(results)} day(s), {len(failed)} left unarchived for retry")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
