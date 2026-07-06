"""Tests for PostgresEscalationStore — in-memory SQLite, no real Postgres,
same rule the rest of the storage-layer tests follow."""

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.postgres.store import PostgresEscalationStore


@pytest.fixture
async def store():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield PostgresEscalationStore(session)
    await engine.dispose()


async def _save(store, *, question="q", embedding=None, tool_group="escalation"):
    return await store.save(
        tool_group=tool_group,
        question=question,
        model_chain=["openrouter:openai/gpt-4o"],
        thinking_budget_tokens=2048,
        reply_schema="EscalationOutput",
        reply_payload={"steps": ["step 1", "step 2"], "final_answer": "42"},
        embedding=embedding,
        thread_id="thread-1",
        user_id=7,
        request_id="req-1",
    )


class TestSave:
    async def test_persists_all_fields(self, store):
        row = await _save(store, embedding=[1.0, 0.0])
        assert row.id
        assert row.question == "q"
        assert row.reply_schema == "EscalationOutput"
        assert row.reply_payload == {"steps": ["step 1", "step 2"], "final_answer": "42"}
        assert row.embedding == [1.0, 0.0]
        assert row.thread_id == "thread-1"
        assert row.user_id == 7
        assert row.request_id == "req-1"
        assert row.promoted_at is None

    async def test_embedding_is_optional(self, store):
        row = await _save(store, embedding=None)
        assert row.embedding is None


class TestFindSimilar:
    async def test_no_rows_returns_none(self, store):
        assert (
            await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.9)
            is None
        )

    async def test_matching_embedding_above_threshold_is_returned(self, store):
        await _save(store, question="original", embedding=[1.0, 0.0])
        hit = await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.9)
        assert hit is not None
        assert hit.question == "original"

    async def test_below_threshold_returns_none(self, store):
        await _save(store, question="unrelated", embedding=[1.0, 0.0])
        hit = await store.find_similar(tool_group="escalation", embedding=[0.0, 1.0], threshold=0.9)
        assert hit is None

    async def test_scoped_to_tool_group(self, store):
        await _save(store, question="other group", embedding=[1.0, 0.0], tool_group="physics")
        hit = await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.9)
        assert hit is None

    async def test_rows_with_no_embedding_are_skipped(self, store):
        await _save(store, question="no embedding", embedding=None)
        hit = await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.0)
        assert hit is None

    async def test_returns_the_best_match_among_several(self, store):
        await _save(store, question="far", embedding=[0.1, 0.99])
        await _save(store, question="close", embedding=[0.99, 0.1])
        hit = await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.5)
        assert hit.question == "close"

    async def test_promoted_rows_are_excluded(self, store):
        row = await _save(store, question="now has a real tool", embedding=[1.0, 0.0])
        await store.mark_promoted(row.id)
        hit = await store.find_similar(tool_group="escalation", embedding=[1.0, 0.0], threshold=0.9)
        assert hit is None


class TestListPending:
    async def test_excludes_promoted_rows(self, store):
        pending = await _save(store, question="pending")
        promoted = await _save(store, question="promoted")
        await store.mark_promoted(promoted.id)

        rows = await store.list_pending()

        assert [r.id for r in rows] == [pending.id]

    async def test_scoped_to_tool_group(self, store):
        await _save(store, question="physics gap", tool_group="physics")
        await _save(store, question="escalation gap", tool_group="escalation")

        rows = await store.list_pending(tool_group="physics")

        assert [r.question for r in rows] == ["physics gap"]

    async def test_newest_first(self, store):
        await _save(store, question="older")
        await _save(store, question="newer")

        rows = await store.list_pending()

        assert [r.question for r in rows] == ["newer", "older"]

    async def test_respects_limit(self, store):
        for i in range(3):
            await _save(store, question=f"q{i}")

        rows = await store.list_pending(limit=2)

        assert len(rows) == 2


class TestMarkPromoted:
    async def test_sets_promoted_at(self, store):
        row = await _save(store)
        assert row.promoted_at is None

        promoted = await store.mark_promoted(row.id)

        assert promoted is not None
        assert promoted.promoted_at is not None

    async def test_unknown_id_returns_none(self, store):
        assert await store.mark_promoted("not-a-real-id") is None


class TestDelete:
    async def test_deletes_an_existing_row(self, store):
        row = await _save(store)

        deleted = await store.delete(row.id)

        assert deleted is True
        assert await store.list_pending() == []

    async def test_unknown_id_returns_false(self, store):
        assert await store.delete("not-a-real-id") is False
