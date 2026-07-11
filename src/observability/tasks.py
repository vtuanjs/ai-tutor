"""Celery Beat schedule for `observability.scheduler.run_if_due` (ADR
0010) — the recurring "run trace archival daily" trigger, run by the same
worker container as `evals.tasks`'s eval-run task
(`local/docker-compose.yml`'s `worker` service,
`celery -A celery_app worker -B --loglevel=info --pool=solo`; `-B` embeds
beat in that one process — the pragmatic choice for one periodic task, no
separate beat service/persistent schedule store needed). In production this
container is expected to be replaced by a k8s CronJob invoking the same
`run_if_due` entry point on the same daily schedule — Celery Beat here is
the local/docker-compose stand-in, not a permanent commitment to Celery for
scheduling.

Registers its task/beat schedule on the *shared* app (`celery_app.py`),
not its own `Celery(...)` instance — see that module's docstring for why
one worker container now runs both this and `evals.tasks`'s task.

`run_if_due` (not `archive_old_traces` directly) is what the task calls —
see `observability.scheduler`'s docstring for why: it's the same
claim-then-complete entry point `api.app`'s startup catch-up check uses, so
a missed/failed Beat fire and a backend restart both self-heal through the
identical, `JobCheckpointStore`-backed safety mechanism rather than two
different ones.
"""

import logging

from celery.schedules import crontab

from celery_app import celery_app
from observability.scheduler import run_if_due
from pkg.utils import run_async

logger = logging.getLogger(__name__)

celery_app.conf.beat_schedule = {
    **celery_app.conf.beat_schedule,
    "archive-traces-daily": {
        "task": "observability.tasks.run_trace_archive",
        "schedule": crontab(hour=0, minute=0),
    },
}


@celery_app.task(name="observability.tasks.run_trace_archive")
def run_trace_archive() -> None:
    ran = run_async(run_if_due())
    logger.info("trace archive task: ran=%s", ran)
