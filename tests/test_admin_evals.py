"""API tests for the `/admin` eval surface (`ai_tutor.api.admin`): suite
list, case list, the selectable-model list, triggering a run, and reading
run/result detail. The runner (`run_golden_set`) and the background run's DB
sink (`get_eval_run_store`) are stubbed — no live model calls, no real
Postgres, same rule the rest of the suite follows."""

from contextlib import asynccontextmanager

import pytest

from ai_tutor.api import admin as admin_module
from ai_tutor.evals.runner import EvalResult
from storages.postgres.models import EvalCaseRow, EvalSuite
from storages.postgres.store import PostgresEvalCatalogStore, PostgresEvalRunStore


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
def _patch_background_run_store(monkeypatch, db_session_factory):
    """`_run_eval_background` (fired via `BackgroundTasks`, which the ASGI
    test client runs to completion before returning the response) opens its
    own session via `get_eval_run_store` — not the FastAPI
    `Depends(get_session)` `db_session_factory` overrides. Point it at the
    same in-memory SQLite engine so a triggered run's background write lands
    somewhere the test can read back."""

    @asynccontextmanager
    async def _factory():
        async with db_session_factory() as session:
            yield PostgresEvalRunStore(session)

    monkeypatch.setattr(admin_module, "get_eval_run_store", _factory)


@pytest.fixture
def stub_run_golden_set(monkeypatch):
    """Replaces the live runner with a canned result per case — no model
    calls, deterministic pass/fail the tests can assert on."""
    calls = []

    async def _fake(cases, *, context=None, judge_model_chain=None, concurrency=5):
        calls.append({"cases": list(cases), "context": context, "concurrency": concurrency})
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

    monkeypatch.setattr(admin_module, "run_golden_set", _fake)
    return calls


class TestSuitesAndModels:
    async def test_list_eval_suites_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/evals/suites", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_eval_suites_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_suite(db_session_factory)
        response = await client.get("/admin/evals/suites", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        assert body[0]["name"] == "golden-set"

    async def test_list_eval_suite_cases_returns_rows(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.get(f"/admin/evals/suites/{suite.id}/cases", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert {row["case_id"] for row in body} == {"case-1", "case-2"}

    async def test_list_eval_suite_cases_missing_suite_404s(self, client, admin_headers):
        response = await client.get(
            "/admin/evals/suites/does-not-exist/cases", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_list_eval_models_returns_known_ids(self, client, admin_headers):
        response = await client.get("/admin/evals/models", headers=admin_headers)
        assert response.status_code == 200
        models = response.json()["models"]
        assert models  # settings always resolve at least the keyless Ollama fallback chain
        assert all(":" in model_id for model_id in models)


class TestTriggerRun:
    async def test_trigger_run_creates_and_completes(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers
        )
        assert response.status_code == 202
        run = response.json()
        assert run["suite_id"] == suite.id
        assert run["status"] == "RUNNING"
        assert len(stub_run_golden_set) == 1
        assert {c.id for c in stub_run_golden_set[0]["cases"]} == {"case-1", "case-2"}

        detail = (await client.get(f"/admin/evals/runs/{run['id']}", headers=admin_headers)).json()
        assert detail["status"] == "DONE"
        assert detail["passed_count"] == 2
        assert detail["total_count"] == 2
        assert len(detail["results"]) == 2
        assert {r["case_id"] for r in detail["results"]} == {"case-1", "case-2"}

    async def test_trigger_run_pins_model_and_judge(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "model": "openrouter:openai/gpt-4o", "judge_model": "x:y"},
            headers=admin_headers,
        )
        run = response.json()
        assert run["model"] == "openrouter:openai/gpt-4o"
        assert run["judge_model"] == "x:y"
        assert stub_run_golden_set[0]["context"] is not None

    async def test_trigger_run_filters_case_ids(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "case_ids": ["case-1"]},
            headers=admin_headers,
        )
        assert response.status_code == 202
        assert [c.id for c in stub_run_golden_set[0]["cases"]] == ["case-1"]

    async def test_trigger_run_unknown_case_id_400s(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "case_ids": ["not-a-case"]},
            headers=admin_headers,
        )
        assert response.status_code == 400
        assert stub_run_golden_set == []

    async def test_trigger_run_unknown_suite_404s(self, client, admin_headers, stub_run_golden_set):
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": "does-not-exist"}, headers=admin_headers
        )
        assert response.status_code == 404

    async def test_trigger_run_requires_admin(self, client, auth_headers):
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": "whatever"}, headers=auth_headers
        )
        assert response.status_code == 403


class TestListRuns:
    async def test_list_eval_runs_returns_rows(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)

        response = await client.get("/admin/evals/runs", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 1
        assert body["items"][0]["suite_id"] == suite.id

    async def test_list_eval_runs_filters_by_suite(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite_a = await _seed_suite(db_session_factory, name="suite-a", case_ids=("a1",))
        suite_b = await _seed_suite(db_session_factory, name="suite-b", case_ids=("b1",))
        await client.post("/admin/evals/runs", json={"suite_id": suite_a.id}, headers=admin_headers)
        await client.post("/admin/evals/runs", json={"suite_id": suite_b.id}, headers=admin_headers)

        response = await client.get(
            f"/admin/evals/runs?suite_id={suite_b.id}", headers=admin_headers
        )
        body = response.json()
        assert [item["suite_id"] for item in body["items"]] == [suite_b.id]

    async def test_get_missing_run_404s(self, client, admin_headers):
        response = await client.get("/admin/evals/runs/does-not-exist", headers=admin_headers)
        assert response.status_code == 404
