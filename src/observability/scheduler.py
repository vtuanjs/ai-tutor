"""Self-scheduling for `observability.archive`'s two-phase export/drop (ADR
0010) — runs inside the FastAPI backend process itself (`api.app`'s
`lifespan`) rather than a dedicated container or a new scheduler dependency
(Celery Beat/pg_cron/a sleep-loop sidecar were all considered and rejected
for this one job; see `observability/archive.py`'s docstring).

`run_if_due` claims today's run via `JobCheckpointStore.claim_daily_run`
(`name="archive_trace"`, `storages.postgres.models.JobCheckpoint`) rather than
assuming a scheduler fired on time — this is what makes the design double
as its own catch-up mechanism: whether the process just started after being
down over midnight, or has been running continuously and the date simply
rolled over, the check is identical. The claim is a two-phase
claim-then-complete, not a single flag, specifically so this design is safe
*and* self-healing under two failure modes at once:

- **Multiple backend instances** (a real production deployment, unlike this
  repo's own single-`backend`-replica `docker-compose.yml`): the initial
  claim is an atomic `INSERT` on `JobCheckpoint`'s `(name, run_date)` primary
  key — a concurrent racing insert gets a unique-constraint violation, so
  only one instance ever wins the claim and calls `archive_old_traces()`
  for a given day; the other 4 (or N) see `claim_daily_run` return `False`
  and skip. No thundering herd, no duplicate archiver runs at the same
  moment.
- **A crashed/failed run**: `mark_completed` is only called *after*
  `archive_old_traces()` returns successfully. A claim that's never
  completed (the process crashed, or the call raised) becomes stealable by
  the next caller — any instance, including this one — once `_STALE_AFTER`
  has elapsed since it was claimed, via an atomic `UPDATE ... WHERE
  completed_at IS NULL AND claimed_at < cutoff`. The staleness window
  (rather than an immediate retry) is deliberate: an instant retry after a
  failure is exactly the thundering-herd scenario multiple instances would
  otherwise hit simultaneously right after the failing tick.

`run_scheduler_loop` is the long-running task `lifespan` starts once at
startup: check-and-run immediately (the catch-up case), then poll on
`_CHECK_INTERVAL_SECONDS` — polling rather than sleeping until a computed
midnight so a clock change/long GC pause/suspended container can't cause a
missed day, at the cost of the actual archive run landing up to one interval
after 00:00 rather than exactly at it (acceptable: the archiver's own
cutoffs are day-granularity, not minute-granularity).
"""

import asyncio
import logging
from datetime import timedelta

from observability.archive import archive_old_traces
from pkg.utils import naive_utcnow
from storages.providers import get_job_checkpoint_store

logger = logging.getLogger(__name__)

_CHECKPOINT_NAME = "archive_trace"
_CHECK_INTERVAL_SECONDS = 1800
# How long a claim can sit incomplete before another tick (this instance or
# a different one) treats it as orphaned and steals it. Comfortably longer
# than `archive_old_traces()` should ever take, short enough that a real
# crash still self-heals the same day rather than waiting for tomorrow.
_STALE_AFTER = timedelta(hours=1)


async def run_if_due() -> bool:
    """Runs the archiver if today isn't already claimed-and-in-progress or
    completed. Returns whether it ran, so the caller can log something more
    useful than "checked"."""
    today = naive_utcnow().date()
    async with get_job_checkpoint_store() as store:
        claimed = await store.claim_daily_run(_CHECKPOINT_NAME, today, stale_after=_STALE_AFTER)
    if not claimed:
        return False
    await archive_old_traces()
    async with get_job_checkpoint_store() as store:
        await store.mark_completed(_CHECKPOINT_NAME, today)
    return True


async def run_scheduler_loop() -> None:
    """Never returns — intended to be wrapped in `asyncio.create_task` from
    `lifespan` and cancelled on shutdown. A failed pass is logged; the
    claim it made is left incomplete (see module docstring), so it's
    retried automatically once `_STALE_AFTER` elapses rather than crashing
    the loop or waiting until tomorrow."""
    while True:
        try:
            if await run_if_due():
                logger.info("trace archive: scheduled run completed")
        except Exception:
            logger.exception("trace archive: scheduled run failed, will retry after stale window")
        await asyncio.sleep(_CHECK_INTERVAL_SECONDS)
