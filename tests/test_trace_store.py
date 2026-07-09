"""Tests for PostgresSessionStore / PostgresTraceStore — in-memory SQLite,
no real Postgres, same rule the rest of the storage-layer tests follow."""

import pytest

from pkg.utils import naive_utcnow
from storages.postgres.models import (
    ScoreType,
    SpanKind,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
)
from storages.postgres.store import PostgresSessionStore, PostgresTraceStore


@pytest.fixture
async def sessions(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresSessionStore(session)


@pytest.fixture
async def traces(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresTraceStore(session)


async def _new_session(store, *, kind=TraceSessionKind.CHAT, user_id=7):
    return await store.create(
        TraceSession(kind=kind, user_id=user_id, thread_id="t-1", request_id="r-1")
    )


class TestSessionLifecycle:
    async def test_create_persists_and_defaults(self, sessions):
        row = await _new_session(sessions)
        assert row.id
        assert row.kind == TraceSessionKind.CHAT
        assert row.span_count == 0
        assert row.ended_at is None

    async def test_finish_denormalizes_rollups(self, sessions):
        row = await _new_session(sessions)
        await sessions.finish(
            row.id,
            ended_at=naive_utcnow(),
            total_cost_usd=0.0123,
            total_tokens=456,
            span_count=3,
        )
        refetched = await sessions.get(row.id)
        assert refetched.total_cost_usd == pytest.approx(0.0123)
        assert refetched.total_tokens == 456
        assert refetched.span_count == 3
        assert refetched.ended_at is not None

    async def test_finish_missing_session_is_noop(self, sessions):
        # Best-effort write path — a finish for an unknown id must not raise.
        await sessions.finish(
            "does-not-exist",
            ended_at=naive_utcnow(),
            total_cost_usd=None,
            total_tokens=None,
            span_count=0,
        )


class TestSessionList:
    async def test_filters_by_kind_and_paginates(self, sessions):
        await _new_session(sessions, kind=TraceSessionKind.CHAT)
        await _new_session(sessions, kind=TraceSessionKind.EVAL)
        await _new_session(sessions, kind=TraceSessionKind.EVAL)

        rows, has_more = await sessions.list(kind=TraceSessionKind.EVAL, limit=1, offset=0)

        assert len(rows) == 1
        assert has_more is True
        assert all(r.kind == TraceSessionKind.EVAL for r in rows)

    async def test_filters_by_user(self, sessions):
        await _new_session(sessions, user_id=1)
        await _new_session(sessions, user_id=2)

        rows, has_more = await sessions.list(user_id=2, limit=10, offset=0)

        assert [r.user_id for r in rows] == [2]
        assert has_more is False


class TestSpansAndScores:
    async def test_add_and_read_back_spans(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="success",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                    duration_ms=850.0,
                ),
                TraceSpan(
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                ),
            ]
        )
        rows = await traces.spans_for_session(session.id)
        assert {r.kind for r in rows} == {SpanKind.MODEL_ATTEMPT, SpanKind.FLOW_METHOD}
        attempt = next(r for r in rows if r.kind == SpanKind.MODEL_ATTEMPT)
        assert attempt.cost_usd == pytest.approx(0.002)
        assert attempt.attributes == {}

    async def test_add_empty_spans_is_noop(self, traces):
        await traces.add_spans([])  # must not raise or commit anything

    async def test_add_and_read_back_scores(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_scores(
            [
                TraceScore(
                    session_id=session.id,
                    name="cost_usd",
                    data_type=ScoreType.NUMERIC,
                    value_num=0.002,
                    comment="openrouter:openai/gpt-4o",
                ),
                TraceScore(
                    session_id=session.id,
                    name="router_degraded",
                    data_type=ScoreType.CATEGORICAL,
                    value_str="model_chain_exhausted",
                ),
            ]
        )
        rows = await traces.scores_for_session(session.id)
        assert {r.name for r in rows} == {"cost_usd", "router_degraded"}
        numeric = next(r for r in rows if r.name == "cost_usd")
        assert numeric.value_num == pytest.approx(0.002)

    async def test_scores_scoped_to_session(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions)
        await traces.add_scores(
            [
                TraceScore(
                    session_id=a.id, name="cost_usd", data_type=ScoreType.NUMERIC, value_num=1.0
                )
            ]
        )
        assert await traces.scores_for_session(b.id) == []
