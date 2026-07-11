"""Reads a single session's rows back out of an archived `trace_spans`/
`trace_scores` Parquet day (`observability.archive`, ADR 0010), for
`/admin`'s session detail view once that day's live partition has been
exported+dropped. `TraceSession.archive_key` is the index that says *which
day* to open (stamped by the archiver) — this module never scans more than
that one day's two files, each filtered by `session_id` via DuckDB.

DuckDB runs entirely against bytes already fetched through the injected
`ObjectStore` (staged to a temp file); it never talks to RustFS/S3 directly,
so `ObjectStore` stays the only configured object-storage access point.

Standalone, same rule as `observability.archive`/`observability.otel`: no
tutor-domain import, depends only on `storages` (`ObjectStore`). Returns
plain dicts (every value a string, since the archive is written with
`all_varchar=true`) rather than typed API models — `api.admin` (the one
package allowed to depend on both this and the wire schemas) does the
reshaping into `SpanSummary`/`ScoreSummary`.
"""

import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from observability.archive import _ARCHIVE_PREFIX, archive_object_key
from storages.interface import ObjectStore


async def _query_table(
    object_store: ObjectStore, table: str, day: date, session_id: str
) -> list[dict[str, Any]]:
    try:
        data, _ = await object_store.get(archive_object_key(table, day))
    except Exception:
        return []
    with tempfile.TemporaryDirectory() as tmpdir:
        parquet_path = Path(tmpdir) / "archive.parquet"
        parquet_path.write_bytes(data)
        con = duckdb.connect()
        result = con.execute(
            f"SELECT * FROM read_parquet('{parquet_path}') WHERE session_id = ?", [session_id]
        )
        columns = [d[0] for d in result.description]
        return [dict(zip(columns, row, strict=True)) for row in result.fetchall()]


def _day_from_archive_key(archive_key: str) -> date:
    return date.fromisoformat(archive_key.removeprefix(f"{_ARCHIVE_PREFIX}/"))


async def query_archived_spans(
    object_store: ObjectStore, archive_key: str, session_id: str
) -> list[dict[str, Any]]:
    return await _query_table(
        object_store, "trace_spans", _day_from_archive_key(archive_key), session_id
    )


async def query_archived_scores(
    object_store: ObjectStore, archive_key: str, session_id: str
) -> list[dict[str, Any]]:
    return await _query_table(
        object_store, "trace_scores", _day_from_archive_key(archive_key), session_id
    )
