"""Unit tests for `evals.tasks`: idempotent per-case persistence
(a redelivered/retried Celery task must not duplicate a result or double-run
finalization) and startup reconciliation of orphaned `RUNNING` runs. Same
in-memory SQLite rule as the rest of the suite — no live model calls, no
real Postgres/Redis."""

from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from evals import tasks as tasks_module
from evals.runner import EvalCase, EvalResult
from task_type import TaskType
from pkg.utils import naive_utcnow
from storages.postgres.models import EvalCaseResult, EvalCaseRow, EvalRun, EvalSuite
from storages.postgres.store import PostgresEvalCatalogStore, PostgresEvalRunStore


def _case(case_id: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        task=TaskType.HINT,
        question=f"question for {case_id}",
        expected_answer="42",
        criteria=["answer_not_in_hints"],
    )


async def _seed_suite(session_factory, *, name="golden-set", case_ids=("case-1", "case-2")):
    async with session_factory() as session:
        store = PostgresEvalCatalogStore(session)
        suite = EvalSuite(name=name, description="test suite", content_hash="h1")
        case_rows = [
            EvalCaseRow(
                suite_id="",
                case_id=case_id,
                task="hint",
                question=f"question for {case_id}",
                expected_answer="42",
                criteria=["answer_not_in_hints"],
            )
            for case_id in case_ids
        ]
        await store.upsert_suite(suite, case_rows)
        return next(s for s in await store.list_suites() if s.name == name)


@pytest.fixture(autouse=True)
def reset_resubmit_attempts(monkeypatch):
    monkeypatch.setattr(tasks_module, "_resubmit_attempts", {})


@pytest.fixture
def patch_task_store(monkeypatch, sqlite_session_factory):
    @asynccontextmanager
    async def _run_store_factory():
        async with sqlite_session_factory() as session:
            yield PostgresEvalRunStore(session)

    @asynccontextmanager
    async def _catalog_store_factory():
        async with sqlite_session_factory() as session:
            yield PostgresEvalCatalogStore(session)

    monkeypatch.setattr(tasks_module, "get_eval_run_store", _run_store_factory)
    monkeypatch.setattr(tasks_module, "get_eval_catalog_store", _catalog_store_factory)


@pytest.fixture
def stub_run_golden_set(monkeypatch):
    async def _fake(
        cases, *, context=None, judge_model_chain=None, concurrency=5, eval_run_id=None
    ):
        return [
            EvalResult(
                case_id=case.id,
                passed=True,
                scores={"answer_not_in_hints": 1.0},
                provider="stub",
                model="stub:model",
                duration_ms=1.0,
            )
            for case in cases
        ]

    monkeypatch.setattr(tasks_module, "run_golden_set", _fake)


class TestIdempotentPersistence:
    async def test_redelivered_case_task_does_not_duplicate_row(
        self, sqlite_session_factory, patch_task_store, stub_run_golden_set
    ):
        suite = await _seed_suite(sqlite_session_factory)
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=["case-1"])
            )

        case = _case("case-1")
        # Simulates a worker crashing after persisting but before acking —
        # the broker redelivers the same message, running the task again.
        await tasks_module._score_and_persist(run.id, 1, case, model=None, judge_model=None)
        await tasks_module._score_and_persist(run.id, 1, case, model=None, judge_model=None)

        async with sqlite_session_factory() as session:
            store = PostgresEvalRunStore(session)
            rows = await store.results_for_run(run.id)
            assert len(rows) == 1
            finished = await store.get_run(run.id)
            assert finished.status == "DONE"
            assert finished.passed_count == 1
            assert finished.total_count == 1

    async def test_two_cases_finalize_exactly_once(
        self, sqlite_session_factory, patch_task_store, stub_run_golden_set
    ):
        suite = await _seed_suite(sqlite_session_factory)
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=["case-1", "case-2"])
            )

        await tasks_module._score_and_persist(
            run.id, 2, _case("case-1"), model=None, judge_model=None
        )
        async with sqlite_session_factory() as session:
            mid = await PostgresEvalRunStore(session).get_run(run.id)
            assert mid.status == "RUNNING"

        await tasks_module._score_and_persist(
            run.id, 2, _case("case-2"), model=None, judge_model=None
        )
        async with sqlite_session_factory() as session:
            store = PostgresEvalRunStore(session)
            finished = await store.get_run(run.id)
            assert finished.status == "DONE"
            assert finished.passed_count == 2
            rows = await store.results_for_run(run.id)
            assert len(rows) == 2


class TestReconcileStaleEvalRuns:
    async def test_resubmits_only_missing_cases_for_stale_run(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory)
        stale_started_at = naive_utcnow() - timedelta(minutes=30)
        async with sqlite_session_factory() as session:
            run_store = PostgresEvalRunStore(session)
            run = await run_store.create_run(
                EvalRun(
                    suite_id=suite.id,
                    status="RUNNING",
                    case_ids=None,
                    started_at=stale_started_at,
                )
            )
            await run_store.add_result(
                _result_row(run.id, "case-1"),
            )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task,
            "delay",
            lambda *args: delayed.append(args),
        )

        await tasks_module.reconcile_stale_eval_runs()

        assert len(delayed) == 1
        resubmitted_run_id, total_count, case_payload, model, judge_model = delayed[0]
        assert resubmitted_run_id == run.id
        assert EvalCase.model_validate_json(case_payload).id == "case-2"

    async def test_does_not_resubmit_recent_running_run(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory)
        async with sqlite_session_factory() as session:
            await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=None)
            )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task,
            "delay",
            lambda *args: delayed.append(args),
        )

        await tasks_module.reconcile_stale_eval_runs()

        assert delayed == []

    async def test_does_not_resubmit_completed_run(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory)
        stale_started_at = naive_utcnow() - timedelta(minutes=30)
        async with sqlite_session_factory() as session:
            await PostgresEvalRunStore(session).create_run(
                EvalRun(
                    suite_id=suite.id,
                    status="DONE",
                    case_ids=None,
                    started_at=stale_started_at,
                )
            )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task,
            "delay",
            lambda *args: delayed.append(args),
        )

        await tasks_module.reconcile_stale_eval_runs()

        assert delayed == []


class TestReconcileThrottling:
    async def test_does_not_resubmit_again_before_retry_gap_elapses(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory, case_ids=("case-1",))
        stale_started_at = naive_utcnow() - timedelta(minutes=30)
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(
                    suite_id=suite.id, status="RUNNING", case_ids=None, started_at=stale_started_at
                )
            )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task, "delay", lambda *args: delayed.append(args)
        )

        await tasks_module.reconcile_stale_eval_runs()
        assert len(delayed) == 1

        # A second sweep immediately after must not resubmit the same case
        # again — it was just attempted, well within RECONCILE_MIN_RETRY_GAP.
        await tasks_module.reconcile_stale_eval_runs()
        assert len(delayed) == 1

        # Once enough time has passed, it's eligible again.
        tasks_module._resubmit_attempts[(run.id, "case-1")] = (
            1,
            naive_utcnow() - tasks_module.RECONCILE_MIN_RETRY_GAP - timedelta(seconds=1),
        )
        await tasks_module.reconcile_stale_eval_runs()
        assert len(delayed) == 2

    async def test_stops_after_max_attempts(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory, case_ids=("case-1",))
        stale_started_at = naive_utcnow() - timedelta(minutes=30)
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(
                    suite_id=suite.id, status="RUNNING", case_ids=None, started_at=stale_started_at
                )
            )

        long_ago = naive_utcnow() - tasks_module.RECONCILE_MIN_RETRY_GAP - timedelta(seconds=1)
        tasks_module._resubmit_attempts[(run.id, "case-1")] = (
            tasks_module.RECONCILE_MAX_ATTEMPTS,
            long_ago,
        )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task, "delay", lambda *args: delayed.append(args)
        )

        await tasks_module.reconcile_stale_eval_runs()

        assert delayed == []

    async def test_manual_reconcile_is_never_throttled(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory, case_ids=("case-1",))
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=None)
            )

        # Already exhausted the automatic sweep's attempt budget...
        tasks_module._resubmit_attempts[(run.id, "case-1")] = (
            tasks_module.RECONCILE_MAX_ATTEMPTS,
            naive_utcnow(),
        )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task, "delay", lambda *args: delayed.append(args)
        )

        # ...but the manual admin action still resubmits it.
        resubmitted = await tasks_module.reconcile_eval_run(run.id)

        assert resubmitted == 1
        assert len(delayed) == 1


class TestReconcileEvalRun:
    async def test_resubmits_missing_cases_regardless_of_age(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory)
        async with sqlite_session_factory() as session:
            run_store = PostgresEvalRunStore(session)
            run = await run_store.create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=None)
            )
            await run_store.add_result(_result_row(run.id, "case-1"))

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task,
            "delay",
            lambda *args: delayed.append(args),
        )

        resubmitted = await tasks_module.reconcile_eval_run(run.id)

        assert resubmitted == 1
        assert EvalCase.model_validate_json(delayed[0][2]).id == "case-2"

    async def test_no_op_for_missing_run(self, sqlite_session_factory, patch_task_store):
        assert await tasks_module.reconcile_eval_run("does-not-exist") == 0

    async def test_no_op_for_completed_run(
        self, sqlite_session_factory, patch_task_store, monkeypatch
    ):
        suite = await _seed_suite(sqlite_session_factory)
        async with sqlite_session_factory() as session:
            run = await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="DONE", case_ids=None)
            )

        delayed = []
        monkeypatch.setattr(
            tasks_module.run_eval_case_task,
            "delay",
            lambda *args: delayed.append(args),
        )

        assert await tasks_module.reconcile_eval_run(run.id) == 0
        assert delayed == []


class TestRunPeriodicReconciliation:
    async def test_exits_immediately_if_stop_event_already_set(self, monkeypatch):
        import asyncio

        calls = []
        monkeypatch.setattr(tasks_module, "reconcile_stale_eval_runs", lambda: calls.append(1))

        stop_event = asyncio.Event()
        stop_event.set()
        await tasks_module.run_periodic_reconciliation(stop_event)

        assert calls == []

    async def test_survives_a_failed_sweep_and_stops_on_next_iteration(self, monkeypatch):
        import asyncio

        calls = []
        stop_event = asyncio.Event()

        async def _sweep():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            stop_event.set()

        monkeypatch.setattr(tasks_module, "reconcile_stale_eval_runs", _sweep)
        monkeypatch.setattr(tasks_module, "RECONCILE_INTERVAL", timedelta(seconds=0))

        await tasks_module.run_periodic_reconciliation(stop_event)

        assert len(calls) == 2


def _result_row(run_id: str, case_id: str) -> EvalCaseResult:
    return EvalCaseResult(run_id=run_id, case_id=case_id, passed=True, scores={})
