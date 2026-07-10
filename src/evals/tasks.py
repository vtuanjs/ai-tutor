"""Durable, per-case execution of admin-triggered eval runs (`POST
/admin/evals/runs`, `api.admin`). One Celery task per `EvalCase` — not one
task for the whole run — so a crash costs at most the case in flight, never
the whole batch: `EvalRun`/`EvalCaseResult` (Postgres, via `storages`) are
the durable source of truth, not Celery's own result backend (unneeded here,
and its SQLAlchemy backend doesn't support `chord`/`group` reliably anyway).

`task_acks_late` + `task_reject_on_worker_lost` give crash recovery for the
common case (a worker process dies mid-case: the broker redelivers the
message to another worker). `reconcile_stale_eval_runs` covers the case the
broker itself doesn't survive (e.g. Redis without persistence restarting
empty): a still-`RUNNING` run older than `EVAL_RUN_STALE_AFTER` gets its
missing cases re-submitted, diffed against `EvalCaseResult` rows already
written. `run_periodic_reconciliation` runs that sweep on a recurring timer
(started from the FastAPI lifespan) rather than once at boot, so a run
orphaned while the app is already up still gets recovered without a restart;
`reconcile_eval_run` is the same resubmit logic scoped to one run, for the
admin-triggered `POST /admin/evals/runs/{run_id}/reconcile` manual retry.
"""

import asyncio
import concurrent.futures
import logging
from datetime import datetime, timedelta

from celery import Celery

from evals.catalog import case_from_row
from evals.runner import EvalCase, run_golden_set, single_model_context, summarize
from pkg.utils import naive_utcnow
from storages.postgres.models import EvalCaseResult, EvalRun
from storages.interface import EvalCatalogStore, EvalRunStore
from storages.providers import get_eval_catalog_store, get_eval_run_store
from storages.redis.settings import get_redis_settings

logger = logging.getLogger(__name__)

# A RUNNING EvalRun older than this with cases still missing a result is
# treated as orphaned (its worker/broker never came back) rather than
# merely slow — comfortably longer than any single case's live-model round
# trip, so a legitimate in-flight run is never mistaken for dead.
EVAL_RUN_STALE_AFTER = timedelta(minutes=15)

# How often `run_periodic_reconciliation` re-sweeps for orphaned runs.
# Shorter than EVAL_RUN_STALE_AFTER so a run doesn't sit stuck for long after
# crossing the staleness threshold, but not so short it hammers Postgres.
RECONCILE_INTERVAL = timedelta(minutes=5)

# Bounds on the *automatic* periodic sweep's resubmissions of the same
# still-missing (run_id, case_id) — without this, a case that never gets a
# result (dead worker with no one restarting it, or a case that keeps failing
# before `add_result` runs) would get a fresh duplicate task queued on every
# single sweep forever: unbounded duplicate Celery messages, and unbounded
# duplicate live-model calls once a worker is available to drain them.
# RECONCILE_MAX_ATTEMPTS caps the total number of automatic resubmissions per
# case; RECONCILE_MIN_RETRY_GAP spaces them out so a merely-slow (not dead)
# case isn't handed a second concurrent execution before the first has had a
# reasonable chance to finish. Deliberately does NOT apply to the manual
# `POST /admin/evals/runs/{run_id}/reconcile` action — that's an explicit,
# human-paced retry, not an unattended loop.
RECONCILE_MAX_ATTEMPTS = 5
RECONCILE_MIN_RETRY_GAP = EVAL_RUN_STALE_AFTER

# In-process bookkeeping only, (run_id, case_id) -> (attempt_count,
# last_attempted_at). Reset on restart — acceptable, since a restart is
# itself a legitimate fresh attempt window (matching the one-shot boot sweep
# this loop replaced). Left unbounded in size: golden-set suites are small
# and admin-triggered, so the number of distinct (run, case) pairs a process
# ever sees in its lifetime stays negligible.
_resubmit_attempts: dict[tuple[str, str], tuple[int, datetime]] = {}


def _should_resubmit(run_id: str, case_id: str, now: datetime) -> bool:
    attempt_count, last_attempted_at = _resubmit_attempts.get((run_id, case_id), (0, None))
    if attempt_count >= RECONCILE_MAX_ATTEMPTS:
        return False
    if last_attempted_at is not None and now - last_attempted_at < RECONCILE_MIN_RETRY_GAP:
        return False
    return True


def _record_resubmit_attempt(run_id: str, case_id: str, now: datetime) -> None:
    attempt_count, _ = _resubmit_attempts.get((run_id, case_id), (0, None))
    _resubmit_attempts[(run_id, case_id)] = (attempt_count + 1, now)


# Falls back to the docker-compose Redis `just up` starts (see
# storages.redis.settings.RedisSettings.url's doc comment) when REDIS_URL
# isn't set — unlike the chat-reply cache, the broker isn't optional once an
# eval run is triggered through Celery.
_broker_url = get_redis_settings().url or "redis://localhost:6380/0"

celery_app = Celery("ai_tutor_evals", broker=_broker_url)
celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_ignore_result=True,
)

# One event loop per worker process, reused across every task it runs —
# `asyncio.run()` would tear the loop down after each call, and the cached
# asyncpg engine (`storages.postgres.session.get_engine`, `@lru_cache`)
# would end up bound to a closed loop on the next task.
_loop: asyncio.AbstractEventLoop | None = None


def _run_async(coro):
    global _loop
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # The common, real-worker case: this thread has no event loop of its
        # own, so nesting our persistent per-process loop here is safe.
        if _loop is None:
            _loop = asyncio.new_event_loop()
        return _loop.run_until_complete(coro)
    # A loop is already running on this thread — e.g. Celery's eager mode
    # (`task_always_eager`, used by tests) invokes the task inline wherever
    # `.delay()` is called, which can be from within an async request
    # handler's own coroutine. Nesting `run_until_complete` on a second loop
    # in that same thread would corrupt asyncio's thread-local running-loop
    # state out from under the caller's loop, so run it on its own loop in a
    # separate thread instead.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _score_and_persist(
    run_id: str, total_count: int, case: EvalCase, *, model: str | None, judge_model: str | None
) -> None:
    context = single_model_context(model) if model else None
    judge_chain = [judge_model] if judge_model else None
    try:
        results = await run_golden_set(
            [case],
            context=context,
            judge_model_chain=judge_chain,
            concurrency=1,
            eval_run_id=run_id,
        )
        result = results[0]
        case_result = EvalCaseResult(
            run_id=run_id,
            case_id=result.case_id,
            session_id=result.session_id,
            passed=result.passed,
            scores=result.scores,
            provider=result.provider,
            model=result.model,
            duration_ms=result.duration_ms,
            notes=result.notes,
        )
    except Exception as exc:  # noqa: BLE001 — a broken case must be recorded as failed, never abort the run
        logger.exception("eval case %s (run %s) failed", case.id, run_id)
        case_result = EvalCaseResult(
            run_id=run_id, case_id=case.id, passed=False, notes=f"task failed: {exc}"
        )

    async with get_eval_run_store() as store:
        await store.add_result(case_result)
        rows = await store.results_for_run(run_id)
        if len(rows) < total_count:
            return
        run = await store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return
        await store.finish_run(
            run_id,
            status="DONE",
            passed_count=sum(1 for r in rows if r.passed),
            total_count=len(rows),
            criterion_means=summarize(rows),
            ended_at=naive_utcnow(),
        )


@celery_app.task(name="evals.run_case")
def run_eval_case_task(
    run_id: str,
    total_count: int,
    case_payload: str,
    model: str | None = None,
    judge_model: str | None = None,
) -> None:
    case = EvalCase.model_validate_json(case_payload)
    _run_async(_score_and_persist(run_id, total_count, case, model=model, judge_model=judge_model))


# Page size for the `list_runs` scan `reconcile_stale_eval_runs` does on
# startup — generous relative to how many runs are ever RUNNING at once, but
# bounded rather than unpaged.
_STALE_SCAN_LIMIT = 200


async def _resubmit_missing_cases(
    run: EvalRun,
    catalog_store: EvalCatalogStore,
    run_store: EvalRunStore,
    *,
    throttle: bool = False,
) -> int:
    """Diffs a RUNNING run's expected cases against its `EvalCaseResult` rows
    and re-queues whatever is missing. Shared by the periodic sweep and the
    single-run manual reconcile — both just differ in which run(s) they call
    this for, and in whether `throttle` applies (see `RECONCILE_MAX_ATTEMPTS`/
    `RECONCILE_MIN_RETRY_GAP`'s docstring: only the unattended periodic sweep
    is throttled, never the manual admin action)."""
    case_rows = await catalog_store.cases_for_suite(run.suite_id)
    cases = [case_from_row(row) for row in case_rows]
    if run.case_ids is not None:
        wanted = set(run.case_ids)
        cases = [case for case in cases if case.id in wanted]
    if not cases:
        return 0
    existing_ids = {result.case_id for result in await run_store.results_for_run(run.id)}
    missing = [case for case in cases if case.id not in existing_ids]
    if throttle:
        now = naive_utcnow()
        resubmittable = [case for case in missing if _should_resubmit(run.id, case.id, now)]
        skipped = len(missing) - len(resubmittable)
        if skipped:
            logger.warning(
                "skipping resubmit for %d case(s) on run %s — exceeded retry attempts/backoff",
                skipped,
                run.id,
            )
        missing = resubmittable
    for case in missing:
        if throttle:
            _record_resubmit_attempt(run.id, case.id, naive_utcnow())
        run_eval_case_task.delay(
            run.id, len(cases), case.model_dump_json(), run.model, run.judge_model
        )
    return len(missing)


async def reconcile_stale_eval_runs() -> None:
    """Sweeps every RUNNING run older than `EVAL_RUN_STALE_AFTER` and
    re-submits missing cases. Covers the gap `task_acks_late`/
    `task_reject_on_worker_lost` can't: those only help when the *worker*
    dies and the broker survives to redeliver the message. If the broker
    itself didn't survive (e.g. Redis without persistence, or the whole
    compose stack restarting together), an orphaned RUNNING run's missing
    cases are re-submitted here instead. Called both once at FastAPI startup
    and repeatedly by `run_periodic_reconciliation` — a run orphaned while
    the app is already up would otherwise never be revisited until the next
    process restart."""
    cutoff = naive_utcnow() - EVAL_RUN_STALE_AFTER
    async with get_eval_run_store() as run_store, get_eval_catalog_store() as catalog_store:
        rows, _ = await run_store.list_runs(limit=_STALE_SCAN_LIMIT, offset=0)
        stale_runs = [row for row in rows if row.status == "RUNNING" and row.started_at < cutoff]
        for run in stale_runs:
            resubmitted = await _resubmit_missing_cases(
                run, catalog_store, run_store, throttle=True
            )
            if resubmitted:
                logger.warning(
                    "resubmitted %d orphaned case(s) for stale eval run %s", resubmitted, run.id
                )


async def reconcile_eval_run(run_id: str) -> int:
    """Admin-triggered manual retry for a single run (`POST
    /admin/evals/runs/{run_id}/reconcile`) — same resubmit logic as
    `reconcile_stale_eval_runs`, scoped to one run and with no staleness-age
    check, so an admin can recover a stuck run immediately instead of waiting
    for the next periodic sweep. Returns the number of cases resubmitted; 0
    if the run doesn't exist, isn't RUNNING, or has nothing missing."""
    async with get_eval_run_store() as run_store, get_eval_catalog_store() as catalog_store:
        run = await run_store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return 0
        return await _resubmit_missing_cases(run, catalog_store, run_store)


async def run_periodic_reconciliation(stop_event: asyncio.Event) -> None:
    """Background loop started from the FastAPI lifespan: re-runs
    `reconcile_stale_eval_runs` every `RECONCILE_INTERVAL` until
    `stop_event` is set, instead of only once at process boot. Each
    iteration is isolated — a failure (e.g. Postgres briefly unreachable)
    is logged and the loop keeps going rather than dying silently."""
    while not stop_event.is_set():
        try:
            await reconcile_stale_eval_runs()
        except Exception:  # noqa: BLE001 — one bad sweep must not kill the loop
            logger.exception("periodic eval run reconciliation failed")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=RECONCILE_INTERVAL.total_seconds())
        except TimeoutError:
            pass
