"""Tests for the Layer-1 group catalog: PostgresToolGroupCatalogStore's
`allowed_group_ids`-filtered, embedding-ranked retrieval + upsert/prune.
In-memory SQLite, stubbed embeddings — no real Postgres, no network, same
rule the rest of the storage-layer tests follow (so retrieval exercises the
Python brute-force path, not pgvector)."""

import pytest
from sqlmodel import select

from storages.postgres import AiToolGroup, PostgresToolGroupCatalogStore


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresToolGroupCatalogStore(session)


async def _seed(store):
    # Two groups close to [1,0,0], one close to [0,1,0].
    await store.upsert(group_id="math", description="math", embedding=[1.0, 0.0, 0.0])
    await store.upsert(group_id="physics", description="physics", embedding=[0.9, 0.1, 0.0])
    await store.upsert(group_id="text", description="text", embedding=[0.0, 1.0, 0.0])


class TestRetrieve:
    async def test_ranks_by_similarity_among_allowed_groups(self, store):
        await _seed(store)
        names = await store.retrieve(
            allowed_group_ids=["math", "physics", "text"], embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert names == ["math", "physics", "text"]

    async def test_respects_limit(self, store):
        await _seed(store)
        names = await store.retrieve(
            allowed_group_ids=["math", "physics", "text"], embedding=[1.0, 0.0, 0.0], limit=1
        )
        assert names == ["math"]

    async def test_filters_to_allowed_groups_only(self, store):
        await _seed(store)
        # "text" is closer to nothing here — but it must never appear since
        # it's not in allowed_group_ids, even though it's in the catalog.
        names = await store.retrieve(
            allowed_group_ids=["math", "physics"], embedding=[0.0, 1.0, 0.0], limit=5
        )
        assert "text" not in names
        assert set(names) == {"math", "physics"}

    async def test_none_embedding_returns_empty(self, store):
        await _seed(store)
        assert await store.retrieve(allowed_group_ids=["math"], embedding=None, limit=5) == []

    async def test_empty_allowed_groups_returns_empty(self, store):
        await _seed(store)
        assert await store.retrieve(allowed_group_ids=[], embedding=[1.0, 0.0, 0.0], limit=5) == []

    async def test_skips_rows_without_embedding(self, store):
        await _seed(store)
        await store.upsert(group_id="chemistry", description="x", embedding=None)
        names = await store.retrieve(
            allowed_group_ids=["math", "physics", "text", "chemistry"],
            embedding=[1.0, 0.0, 0.0],
            limit=5,
        )
        assert "chemistry" not in names


class TestUpsert:
    async def test_updates_existing_row_in_place(self, store, sqlite_session_factory):
        await store.upsert(group_id="math", description="old", embedding=[1.0, 0.0, 0.0])
        await store.upsert(group_id="math", description="new", embedding=[0.0, 1.0, 0.0])
        async with sqlite_session_factory() as session:
            rows = (
                await session.exec(select(AiToolGroup).where(AiToolGroup.group_id == "math"))
            ).all()
        assert len(rows) == 1
        assert rows[0].description == "new"


class TestPrune:
    async def test_deletes_rows_not_in_keep(self, store, sqlite_session_factory):
        await _seed(store)
        deleted = await store.prune(["math"])
        assert deleted == 2
        async with sqlite_session_factory() as session:
            remaining = {r.group_id for r in (await session.exec(select(AiToolGroup))).all()}
        assert remaining == {"math"}

    async def test_noop_when_all_kept(self, store):
        await _seed(store)
        assert await store.prune(["math", "physics", "text"]) == 0
