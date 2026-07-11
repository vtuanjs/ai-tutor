"""The claim-then-complete core of `observability.archive`'s self-scheduled
trace archival (ADR 0010), shared by two independent triggers:

- **Celery Beat** (`observability/tasks.py`, `local/docker-compose.yml`'s
  `trace-archiver` service) fires `run_if_due` daily at 00:00 — the actual
  recurring schedule. In production this is expected to be replaced by a
  k8s CronJob calling the same task/entrypoint; Beat here is the local/
  docker-compose equivalent, not a permanent architectural commitment.
- **`api.app`'s `lifespan`** calls `run_if_due` once at backend startup —
  the catch-up check for "Beat (or its worker, or its container) was down
  over a scheduled 00:00 fire, so today's run never happened."

Both call the exact same function, so both get the exact same safety
property for free: `run_if_due` claims today's run via
`JobCheckpointStore.claim_daily_run` (`name="archive_trace"`,
`storages.postgres.models.JobCheckpoint`) rather than assuming its caller
is the only thing that could ever trigger a run. The claim is two-phase
(claim, then complete only on success), which is what makes this safe
*and* self-healing under two failure modes at once:

- **Multiple triggers/instances** (Beat firing, a backend replica's startup
  check, or several backend replicas all starting around the same time):
  the initial claim is an atomic `INSERT` on `JobCheckpoint`'s
  `(name, run_date)` primary key — a concurrent racing insert gets a
  unique-constraint violation, so only one caller ever wins the claim and
  calls `archive_old_traces()` for a given day. Everyone else sees
  `claim_daily_run` return `False` and skips. No thundering herd, no
  duplicate archiver runs at the same moment.
- **A crashed/failed run**: `mark_completed` is only called *after*
  `archive_old_traces()` returns successfully. A claim that's never
  completed (the process crashed, or the call raised) becomes stealable by
  the next caller — Beat's next scheduled fire, another backend replica's
  startup check, anything — once `_STALE_AFTER` has elapsed since it was
  claimed, via an atomic `UPDATE ... WHERE completed_at IS NULL AND
  claimed_at < cutoff`. The staleness window (rather than an immediate
  retry) is deliberate: an instant retry right after a failure is exactly
  the thundering-herd scenario multiple instances would otherwise hit
  simultaneously.
"""

import logging
from datetime import timedelta

from observability.archive import archive_old_traces
from pkg.utils import naive_utcnow
from storages.providers import get_job_checkpoint_store

logger = logging.getLogger(__name__)

_CHECKPOINT_NAME = "archive_trace"
# How long a claim can sit incomplete before another caller (Beat's next
# fire, a backend startup check, a different replica) treats it as orphaned
# and steals it. Comfortably longer than `archive_old_traces()` should ever
# take, short enough that a real crash still self-heals the same day rather
# than waiting for tomorrow.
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
