"""Unit tests for `observability.scheduler`: the two-phase
claim-then-complete `JobCheckpointStore` flow that lets the backend process
self-schedule trace archival (ADR 0010) — runs once at startup (catch-up)
and on a poll loop, can't double-run if raced across instances, and
self-heals a failed run after its staleness window instead of stalling
until the next calendar day."""

from contextlib import asynccontextmanager
from datetime import date, timedelta

from observability import scheduler
from pkg.utils import naive_utcnow


class _FakeCheckpointStore:
    """In-memory stand-in for `storages.interface.JobCheckpointStore` — same
    claim/steal/complete semantics as `PostgresJobCheckpointStore`, no real
    Postgres in tests."""

    def __init__(self) -> None:
        self._claimed_at: dict[tuple[str, date], object] = {}
        self._completed: set[tuple[str, date]] = set()

    async def claim_daily_run(self, name: str, run_date: date, *, stale_after: timedelta) -> bool:
        key = (name, run_date)
        now = naive_utcnow()
        if key not in self._claimed_at:
            self._claimed_at[key] = now
            return True
        if key in self._completed:
            return False
        if now - self._claimed_at[key] >= stale_after:
            self._claimed_at[key] = now
            return True
        return False

    async def mark_completed(self, name: str, run_date: date) -> None:
        self._completed.add((name, run_date))


def _patch_checkpoint_store(monkeypatch, store: _FakeCheckpointStore) -> None:
    @asynccontextmanager
    async def _get_checkpoint_store():
        yield store

    monkeypatch.setattr(scheduler, "get_job_checkpoint_store", _get_checkpoint_store)


def _fake_archiver(monkeypatch, calls: list, *, raises: bool = False):
    async def _fake_archive_old_traces():
        calls.append("ran")
        if raises:
            raise RuntimeError("boom")
        return ([], [])

    monkeypatch.setattr(scheduler, "archive_old_traces", _fake_archive_old_traces)


async def test_run_if_due_runs_and_completes_when_never_claimed(monkeypatch):
    store = _FakeCheckpointStore()
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is True
    assert calls == ["ran"]
    assert ("archive_trace", naive_utcnow().date()) in store._completed


async def test_run_if_due_skips_when_already_completed_today(monkeypatch):
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    await store.claim_daily_run("archive_trace", today, stale_after=timedelta(hours=1))
    await store.mark_completed("archive_trace", today)
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is False
    assert calls == []


async def test_run_if_due_skips_a_fresh_in_progress_claim(monkeypatch):
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    await store.claim_daily_run("archive_trace", today, stale_after=timedelta(hours=1))
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is False
    assert calls == []


async def test_failed_run_leaves_claim_incomplete_and_is_not_marked_done(monkeypatch):
    store = _FakeCheckpointStore()
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls, raises=True)

    try:
        await scheduler.run_if_due()
    except RuntimeError:
        pass

    assert calls == ["ran"]
    assert ("archive_trace", naive_utcnow().date()) not in store._completed


async def test_stale_incomplete_claim_can_be_stolen_and_retried():
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    stale_after = timedelta(seconds=0)  # anything is immediately "stale" for this test

    first = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)
    second = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)

    assert first is True
    assert second is True  # never completed + past stale_after -> stealable


async def test_concurrent_fresh_claims_for_the_same_day_only_one_wins():
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    stale_after = timedelta(hours=1)

    first = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)
    second = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)

    assert first is True
    assert second is False
