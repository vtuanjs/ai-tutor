"""Unit tests for `observability.scheduler`: the `CheckpointStore`-backed
claim that lets the backend process self-schedule trace archival (ADR
0010) — runs once at startup (catch-up) and on a poll loop, with no
separate container/scheduler, and can't double-run if raced."""

from contextlib import asynccontextmanager
from datetime import date

from observability import scheduler
from pkg.utils import naive_utcnow


class _FakeCheckpointStore:
    """In-memory stand-in for `storages.interface.CheckpointStore` — same
    `(name, run_date)`-claim semantics as `PostgresCheckpointStore`, no real
    Postgres in tests."""

    def __init__(self) -> None:
        self._claimed: set[tuple[str, date]] = set()

    async def claim_daily_run(self, name: str, run_date: date) -> bool:
        key = (name, run_date)
        if key in self._claimed:
            return False
        self._claimed.add(key)
        return True


def _patch_checkpoint_store(monkeypatch, store: _FakeCheckpointStore) -> None:
    @asynccontextmanager
    async def _get_checkpoint_store():
        yield store

    monkeypatch.setattr(scheduler, "get_checkpoint_store", _get_checkpoint_store)


async def test_run_if_due_runs_when_never_claimed(monkeypatch):
    store = _FakeCheckpointStore()
    _patch_checkpoint_store(monkeypatch, store)
    calls = []

    async def _fake_archive_old_traces():
        calls.append("ran")
        return ([], [])

    monkeypatch.setattr(scheduler, "archive_old_traces", _fake_archive_old_traces)

    ran = await scheduler.run_if_due()

    assert ran is True
    assert calls == ["ran"]


async def test_run_if_due_skips_when_already_claimed_today(monkeypatch):
    store = _FakeCheckpointStore()
    await store.claim_daily_run("archive_trace", naive_utcnow().date())
    _patch_checkpoint_store(monkeypatch, store)
    calls = []

    async def _fake_archive_old_traces():
        calls.append("ran")
        return ([], [])

    monkeypatch.setattr(scheduler, "archive_old_traces", _fake_archive_old_traces)

    ran = await scheduler.run_if_due()

    assert ran is False
    assert calls == []


async def test_run_if_due_runs_when_prior_claim_was_a_different_day(monkeypatch):
    store = _FakeCheckpointStore()
    await store.claim_daily_run("archive_trace", date(2020, 1, 1))
    _patch_checkpoint_store(monkeypatch, store)
    calls = []

    async def _fake_archive_old_traces():
        calls.append("ran")
        return ([], [])

    monkeypatch.setattr(scheduler, "archive_old_traces", _fake_archive_old_traces)

    ran = await scheduler.run_if_due()

    assert ran is True
    assert calls == ["ran"]


async def test_concurrent_claims_for_the_same_day_only_one_wins():
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()

    first = await store.claim_daily_run("archive_trace", today)
    second = await store.claim_daily_run("archive_trace", today)

    assert first is True
    assert second is False
