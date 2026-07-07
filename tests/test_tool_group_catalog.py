"""Tests for the Layer-1a group catalog: PostgresToolGroupCatalogStore's
`allowed_group_ids`-filtered retrieval, which ranks each group by the MAX
similarity across its `ai_tool_group_exemplars` rows (not a single
description vector), plus upsert/replace_exemplars/prune. In-memory SQLite,
stubbed embeddings — no real Postgres, no network, same rule the rest of the
storage-layer tests follow (so retrieval exercises the Python brute-force
path, not pgvector)."""

import pytest
from sqlmodel import select

from storages.postgres import AiToolGroup, AiToolGroupExemplar, PostgresToolGroupCatalogStore


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresToolGroupCatalogStore(session)


async def _seed(store):
    # Two groups whose closest exemplar is near [1,0,0], one near [0,1,0].
    await store.upsert(group_id="math", description="math", embedding=None)
    await store.replace_exemplars(group_id="math", exemplars=[("m", [1.0, 0.0, 0.0])])
    await store.upsert(group_id="physics", description="physics", embedding=None)
    await store.replace_exemplars(group_id="physics", exemplars=[("p", [0.9, 0.1, 0.0])])
    await store.upsert(group_id="text", description="text", embedding=None)
    await store.replace_exemplars(group_id="text", exemplars=[("t", [0.0, 1.0, 0.0])])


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
        await store.replace_exemplars(group_id="chemistry", exemplars=[("x", None)])
        names = await store.retrieve(
            allowed_group_ids=["math", "physics", "text", "chemistry"],
            embedding=[1.0, 0.0, 0.0],
            limit=5,
        )
        assert "chemistry" not in names

    async def test_ranked_by_max_similarity_across_exemplars(self, store):
        # A group whose *best* exemplar matches wins, even if its other
        # exemplars are far — MAX across exemplars, not average.
        await store.upsert(group_id="math", description="math", embedding=None)
        await store.replace_exemplars(
            group_id="math", exemplars=[("far", [0.0, 1.0, 0.0]), ("near", [1.0, 0.0, 0.0])]
        )
        await store.upsert(group_id="text", description="text", embedding=None)
        await store.replace_exemplars(group_id="text", exemplars=[("mid", [0.6, 0.6, 0.0])])
        names = await store.retrieve(
            allowed_group_ids=["math", "text"], embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert names[0] == "math"  # its 'near' exemplar beats text's single 'mid' one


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


class TestReplaceExemplars:
    async def test_overwrites_prior_exemplars(self, store, sqlite_session_factory):
        await store.upsert(group_id="math", description="math", embedding=None)
        await store.replace_exemplars(
            group_id="math", exemplars=[("a", [1.0, 0.0]), ("b", [0.0, 1.0])]
        )
        embedded = await store.replace_exemplars(group_id="math", exemplars=[("c", [1.0, 0.0])])
        assert embedded == 1
        async with sqlite_session_factory() as session:
            rows = (
                await session.exec(
                    select(AiToolGroupExemplar).where(AiToolGroupExemplar.group_id == "math")
                )
            ).all()
        assert {r.exemplar_text for r in rows} == {"c"}


class TestCatalogHash:
    async def test_defaults_empty_then_roundtrips(self, store):
        await store.upsert(group_id="math", description="math", embedding=None)
        assert await store.get_catalog_hashes() == {"math": ""}
        await store.set_catalog_hash("math", "abc123")
        assert await store.get_catalog_hashes() == {"math": "abc123"}

    async def test_set_is_noop_for_absent_group(self, store):
        await store.set_catalog_hash("ghost", "deadbeef")  # no row → no-op, no error
        assert await store.get_catalog_hashes() == {}


class TestPrune:
    async def test_deletes_rows_not_in_keep(self, store, sqlite_session_factory):
        await _seed(store)
        deleted = await store.prune(["math"])
        assert deleted == 2
        async with sqlite_session_factory() as session:
            remaining = {r.group_id for r in (await session.exec(select(AiToolGroup))).all()}
            # Pruned groups' exemplars are cleaned up too, so retrieval can't
            # surface a group that no longer exists.
            exemplar_groups = {
                r.group_id for r in (await session.exec(select(AiToolGroupExemplar))).all()
            }
        assert remaining == {"math"}
        assert exemplar_groups == {"math"}

    async def test_noop_when_all_kept(self, store):
        await _seed(store)
        assert await store.prune(["math", "physics", "text"]) == 0
