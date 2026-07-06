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
        steps=["step 1", "step 2"],
        final_answer="42",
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
        assert row.steps == ["step 1", "step 2"]
        assert row.final_answer == "42"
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
