"""Tests for `storages.postgres.PostgresEmbeddingCacheStore` — in-memory
SQLite, no real Postgres, same rule the rest of the storage-layer tests
follow. Unlike every other Postgres*Store test, this one doesn't inject a
session — `PostgresEmbeddingCacheStore` opens its own per call (see its
docstring), so these tests patch `get_engine` instead."""

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel

import storages.postgres.store as store_module
from storages.postgres.store import PostgresEmbeddingCacheStore


@pytest.fixture
async def engine(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    monkeypatch.setattr(store_module, "get_engine", lambda: engine)
    yield engine
    await engine.dispose()


def _backend(**overrides):
    kwargs = {
        "tool_group": "escalation",
        "question": "q",
        "model_chain": ["openrouter:openai/gpt-4o"],
        "thinking_budget_tokens": 2048,
    }
    kwargs.update(overrides)
    return PostgresEmbeddingCacheStore(**kwargs)


class TestFindSimilar:
    async def test_no_rows_returns_none(self, engine):
        backend = _backend()
        assert (
            await backend.find_similar(
                namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
            )
            is None
        )

    async def test_matching_embedding_above_threshold_is_returned(self, engine):
        writer = _backend(question="original")
        await writer.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        reader = _backend()
        payload = await reader.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert payload == {"final_answer": "42"}

    async def test_below_threshold_returns_none(self, engine):
        writer = _backend()
        await writer.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        reader = _backend()
        payload = await reader.find_similar(
            namespace="EscalationOutput", embedding=[0.0, 1.0], threshold=0.9
        )

        assert payload is None

    async def test_mismatched_namespace_returns_none(self, engine):
        writer = _backend()
        await writer.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        reader = _backend()
        payload = await reader.find_similar(
            namespace="SomeOtherSchema", embedding=[1.0, 0.0], threshold=0.9
        )

        assert payload is None

    async def test_scoped_to_tool_group(self, engine):
        writer = _backend(tool_group="physics")
        await writer.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        reader = _backend(tool_group="escalation")
        payload = await reader.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert payload is None

    async def test_lookup_failure_returns_none(self, engine, monkeypatch):
        def _broken_engine():
            raise RuntimeError("db down")

        monkeypatch.setattr(store_module, "get_engine", _broken_engine)
        backend = _backend()

        assert (
            await backend.find_similar(
                namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
            )
            is None
        )


class TestSave:
    async def test_persists_bound_construction_args(self, engine):
        backend = _backend(question="a hard question", thinking_budget_tokens=4096)

        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        payload = await _backend().find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )
        assert payload == {"final_answer": "42"}

    async def test_save_failure_is_swallowed(self, engine, monkeypatch):
        def _broken_engine():
            raise RuntimeError("db down")

        monkeypatch.setattr(store_module, "get_engine", _broken_engine)
        backend = _backend()

        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )
