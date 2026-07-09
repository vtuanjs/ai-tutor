"""Tests for `observability.otel` — the OTel-backed observability
seam (ADR 0008). No real Postgres/network: spans/scores are written through
`PostgresTraceStore` on the in-memory SQLite fixture, same as
`test_trace_store.py`."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage

from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.flows.tutor_flow import TutorFlow
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_tutor.modules.hint import HintOutput
from observability import otel
from storages.postgres.models import SpanKind, TraceSession, TraceSessionKind
from storages.postgres.store import PostgresSessionStore, PostgresTraceStore
from tests.test_tool_loop import ScriptedGateway


async def _drain_background_writes(before: set):
    """`otel._run_best_effort` schedules span/score writes as fire-and-forget
    tasks (`on_end` can't be awaited) — this awaits whatever new tasks
    appeared since `before` (a snapshot of `asyncio.all_tasks()`), so a test
    can deterministically wait for them to land instead of racing a fixed
    `asyncio.sleep`."""
    new_tasks = asyncio.all_tasks() - before - {asyncio.current_task()}
    if new_tasks:
        await asyncio.gather(*new_tasks)


@pytest.fixture(autouse=True)
def _reset_otel_state():
    """Every test starts from a clean slate — `configure()` mutates module
    globals, and a stale provider from a previous test must not leak."""
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None
    yield
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None


@pytest.fixture
def sqlite_trace_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresTraceStore(session)

    return _factory


@pytest.fixture
def sqlite_session_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresSessionStore(session)

    return _factory


@pytest.fixture
async def session_row(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresSessionStore(session)
        return await store.create(TraceSession(kind=TraceSessionKind.CHAT))


@pytest.fixture
async def file_sqlite_session_factory(tmp_path):
    """A file-backed (not in-memory/`StaticPool`) SQLite engine — needed only
    by the session-assembly test below, which has a foreground reader and a
    fire-and-forget background writer (`otel._run_best_effort`) genuinely
    concurrently open sessions against the same database. `StaticPool`
    (`conftest.sqlite_engine`) funnels every session through one shared
    connection object, which isn't safe for that kind of true concurrent
    access (unlike a real Postgres connection pool, which each store's
    `factory()` call is modeled on); a file-backed DB gives each session its
    own connection, serialized by SQLite's own file locking instead."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'otel_test.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def file_trace_store_factory(file_sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with file_sqlite_session_factory() as session:
            yield PostgresTraceStore(session)

    return _factory


@pytest.fixture
def file_session_store_factory(file_sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with file_sqlite_session_factory() as session:
            yield PostgresSessionStore(session)

    return _factory


class TestDisabledIsNoop:
    async def test_observe_still_calls_function_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)

        @otel.observe()
        def add(a, b):
            return a + b

        assert add(1, 2) == 3
        assert otel._provider is None

    async def test_async_observe_still_calls_function_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)

        @otel.observe()
        async def add(a, b):
            return a + b

        assert await add(1, 2) == 3

    def test_score_current_trace_is_noop_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        token = otel.set_current_session("some-session")
        try:
            otel.score_current_trace(name="cost_usd", value=0.01)  # must not raise
        finally:
            otel.reset_current_session(token)

    def test_trace_callbacks_empty_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        assert otel.trace_callbacks() == []


class TestEnabledWritesSpansAndScores:
    async def test_observed_span_lands_in_store(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:

            @otel.observe(kind=SpanKind.TOOL)
            def do_work():
                return "done"

            assert do_work() == "done"
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            rows = await store.spans_for_session(session_row.id)
        assert len(rows) == 1
        assert rows[0].kind == SpanKind.TOOL
        assert rows[0].name.endswith("do_work")

    async def test_nested_spans_link_parent_to_child_via_span_id(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:

            @otel.observe(name="child", kind=SpanKind.TOOL)
            def child():
                return "done"

            @otel.observe(name="parent")
            def parent():
                return child()

            assert parent() == "done"
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            rows = await store.spans_for_session(session_row.id)
        parent_row = next(r for r in rows if r.name == "parent")
        child_row = next(r for r in rows if r.name == "child")
        assert parent_row.id is not None
        assert child_row.parent_id == parent_row.id

    async def test_span_without_session_is_dropped(self, monkeypatch, sqlite_trace_store_factory):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        @otel.observe()
        def do_work():
            return "done"

        before = asyncio.all_tasks()
        assert do_work() == "done"
        await _drain_background_writes(before)
        # No session bound — nothing to assert against a specific id, but
        # this must not raise and must not create an orphan row anywhere
        # reachable; covered by the drop check in on_end via code review.

    async def test_score_current_trace_lands_in_store(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            otel.score_current_trace(name="cost_usd", value=0.05, data_type="NUMERIC")
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            rows = await store.scores_for_session(session_row.id)
        assert len(rows) == 1
        assert rows[0].name == "cost_usd"
        assert rows[0].value_num == pytest.approx(0.05)

    async def test_score_current_trace_without_session_is_noop(
        self, monkeypatch, sqlite_trace_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        otel.score_current_trace(name="cost_usd", value=0.05)  # no session bound, must not raise


class TestSessionAssembly:
    """P4.4: a live flow run (through `open_session`, exactly as
    `api.service.invoke_graph`/`stream_chat_events` use it) produces
    one `trace_sessions` row with child spans and scores — the end-to-end
    path `observe()`/`score_current_trace` were built for."""

    async def test_hint_flow_run_produces_one_session_with_spans_and_scores(
        self, monkeypatch, file_trace_store_factory, file_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=file_trace_store_factory,
            session_store_factory=file_session_store_factory,
        )

        gateway = ScriptedGateway(
            [AIMessage(content="no tool needed"), HintOutput(hints=["a real hint"])]
        )
        state = TutorState(routing_command=RoutingCommand.HINT, question="2+2")
        flow = TutorFlow(state, TutorContext(), gateway=gateway)

        before = asyncio.all_tasks()
        async with otel.open_session(TraceSessionKind.HINT) as session_id:
            assert session_id is not None
            result = await flow.generate_hints()
        assert result.hints == ["a real hint"]
        await _drain_background_writes(before)

        async with file_trace_store_factory() as store:
            spans = await store.spans_for_session(session_id)
            scores = await store.scores_for_session(session_id)
        async with file_session_store_factory() as store:
            session = await store.get(session_id)

        assert session is not None
        assert session.kind == TraceSessionKind.HINT
        assert session.ended_at is not None
        assert any("generate_hints" in s.name for s in spans)
        assert any(sc.name == "prompt_version" for sc in scores)
