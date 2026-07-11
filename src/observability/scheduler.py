"""Self-scheduling for `observability.archive`'s two-phase export/drop (ADR
0010) — runs inside the FastAPI backend process itself (`api.app`'s
`lifespan`) rather than a dedicated container or a new scheduler dependency
(Celery Beat/pg_cron/a sleep-loop sidecar were all considered and rejected
for this one job; see `observability/archive.py`'s docstring).

`run_if_due` claims today's run via `CheckpointStore.claim_daily_run`
(`name="archive_trace"`, `storages.postgres.models.Checkpoint`) rather than
assuming a scheduler fired on time — this is what makes the design double
as its own catch-up mechanism: whether the process just started after being
down over midnight, or has been running continuously and the date simply
rolled over, the check is identical. The claim is a single atomic `INSERT`
(a unique-constraint violation on the `(name, run_date)` primary key means
someone already claimed it), so it's also safe if this ever runs from more
than one backend process at once — unlike a plain read-then-write check,
two processes racing here can't both "win" and run the same day twice.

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

from observability.archive import archive_old_traces
from pkg.utils import naive_utcnow
from storages.providers import get_checkpoint_store

logger = logging.getLogger(__name__)

_CHECKPOINT_NAME = "archive_trace"
_CHECK_INTERVAL_SECONDS = 1800


async def run_if_due() -> bool:
    """Runs the archiver if it hasn't already run today (claimed via
    `CheckpointStore`). Returns whether it ran, so the caller can log
    something more useful than "checked". Claims the day *before* running
    (not after) — a crash mid-archive leaves the day claimed rather than
    retried on the next tick, which is fine since `archive_old_traces()` is
    itself idempotent and safe to also run manually (`just archive-traces`)
    in that case."""
    today = naive_utcnow().date()
    async with get_checkpoint_store() as store:
        claimed = await store.claim_daily_run(_CHECKPOINT_NAME, today)
    if not claimed:
        return False
    await archive_old_traces()
    return True


async def run_scheduler_loop() -> None:
    """Never returns — intended to be wrapped in `asyncio.create_task` from
    `lifespan` and cancelled on shutdown. A failed pass is logged and
    retried on the next tick rather than crashing the loop; the archiver's
    own idempotency means a delayed run is never a correctness problem."""
    while True:
        try:
            if await run_if_due():
                logger.info("trace archive: scheduled run completed")
        except Exception:
            logger.exception("trace archive: scheduled run failed, will retry next tick")
        await asyncio.sleep(_CHECK_INTERVAL_SECONDS)
