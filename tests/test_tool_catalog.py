"""Tests for the Layer-2 tool catalog: PostgresToolCatalogStore's
group-scoped, embedding-ranked retrieval + upsert/prune, and the
`sync_tool_catalog` job that populates it from the in-code registry. In-memory
SQLite, stubbed embeddings — no real Postgres, no network, same rule the rest
of the storage-layer tests follow (so retrieval exercises the Python
brute-force path, not pgvector)."""

from contextlib import asynccontextmanager

import pytest
from sqlmodel import select

from ai_tutor.tool_names import ToolGroup
from ai_tutor.tools import RAW_TOOLS_BY_GROUP, TOOL_GROUP_DESCRIPTIONS, TOOL_GROUP_OF
from ai_tutor.tools.catalog import (
    sync_tool_catalog,
    tool_discovery_text,
    tool_schema_json,
)
from storages.postgres import (
    AiTool,
    AiToolGroup,
    PostgresToolCatalogStore,
    PostgresToolGroupCatalogStore,
)


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresToolCatalogStore(session)


async def _seed(store):
    # Two math tools and one text tool, with distinct 3-d embeddings.
    await store.upsert(
        name="add", group_id="math", description="add", schema_json={}, embedding=[1.0, 0.0, 0.0]
    )
    await store.upsert(
        name="mul", group_id="math", description="mul", schema_json={}, embedding=[0.0, 1.0, 0.0]
    )
    await store.upsert(
        name="upper",
        group_id="text",
        description="upper",
        schema_json={},
        embedding=[1.0, 0.0, 0.0],
    )


class TestRetrieve:
    async def test_ranks_by_similarity_within_group(self, store):
        await _seed(store)
        # Closest to "add"'s [1,0,0]; "upper" shares that vector but is a
        # different group and must not leak in.
        names = await store.retrieve(group_id="math", embedding=[0.9, 0.1, 0.0], limit=5)
        assert names == ["add", "mul"]

    async def test_respects_limit(self, store):
        await _seed(store)
        names = await store.retrieve(group_id="math", embedding=[0.9, 0.1, 0.0], limit=1)
        assert names == ["add"]

    async def test_group_scoped(self, store):
        await _seed(store)
        names = await store.retrieve(group_id="text", embedding=[1.0, 0.0, 0.0], limit=5)
        assert names == ["upper"]

    async def test_none_embedding_returns_empty(self, store):
        await _seed(store)
        assert await store.retrieve(group_id="math", embedding=None, limit=5) == []

    async def test_skips_rows_without_embedding(self, store):
        await _seed(store)
        await store.upsert(
            name="noemb", group_id="math", description="x", schema_json={}, embedding=None
        )
        names = await store.retrieve(group_id="math", embedding=[0.9, 0.1, 0.0], limit=5)
        assert "noemb" not in names


class TestUpsert:
    async def test_updates_existing_row_in_place(self, store, sqlite_session_factory):
        await store.upsert(
            name="add",
            group_id="math",
            description="old",
            schema_json={},
            embedding=[1.0, 0.0, 0.0],
        )
        await store.upsert(
            name="add",
            group_id="math",
            description="new",
            schema_json={"k": 1},
            embedding=[0.0, 1.0, 0.0],
        )
        async with sqlite_session_factory() as session:
            rows = (await session.exec(select(AiTool).where(AiTool.name == "add"))).all()
        assert len(rows) == 1
        assert rows[0].description == "new"
        assert rows[0].tool_schema == {"k": 1}


class TestPrune:
    async def test_deletes_rows_not_in_keep(self, store, sqlite_session_factory):
        await _seed(store)
        deleted = await store.prune(["add"])
        assert deleted == 2
        async with sqlite_session_factory() as session:
            remaining = {r.name for r in (await session.exec(select(AiTool))).all()}
        assert remaining == {"add"}

    async def test_noop_when_all_kept(self, store):
        await _seed(store)
        assert await store.prune(["add", "mul", "upper"]) == 0


class TestSchemaHelpers:
    def test_discovery_text_and_schema(self):
        tool = RAW_TOOLS_BY_GROUP[ToolGroup.MATH][0]
        text = tool_discovery_text(tool)
        assert tool.name in text and tool.description in text
        schema = tool_schema_json(tool)
        assert schema["type"] == "function"
        assert schema["function"]["name"] == tool.name


def _patch_catalog_providers(monkeypatch, sqlite_session_factory):
    @asynccontextmanager
    async def fake_tool_provider():
        async with sqlite_session_factory() as session:
            yield PostgresToolCatalogStore(session)

    @asynccontextmanager
    async def fake_group_provider():
        async with sqlite_session_factory() as session:
            yield PostgresToolGroupCatalogStore(session)

    monkeypatch.setattr("ai_tutor.tools.catalog.get_tool_catalog_store", fake_tool_provider)
    monkeypatch.setattr("ai_tutor.tools.catalog.get_tool_group_catalog_store", fake_group_provider)


class TestSyncToolCatalog:
    async def test_populates_catalog_from_registry(self, sqlite_session_factory, monkeypatch):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)

        async def fake_embed(text: str):
            return [float(len(text)), 1.0, 0.0]

        result = await sync_tool_catalog(embed=fake_embed)

        total_tools = sum(len(tools) for tools in RAW_TOOLS_BY_GROUP.values())
        assert result.tools_upserted == total_tools
        assert result.tools_embedded == total_tools
        assert result.tools_pruned == 0
        assert result.groups_upserted == len(TOOL_GROUP_DESCRIPTIONS)
        assert result.groups_embedded == len(TOOL_GROUP_DESCRIPTIONS)
        assert result.groups_pruned == 0

        async with sqlite_session_factory() as session:
            rows = (await session.exec(select(AiTool))).all()
            group_rows = (await session.exec(select(AiToolGroup))).all()
        assert len(rows) == total_tools
        # Every row is tagged with the group its tool belongs to.
        for row in rows:
            assert row.group_id == TOOL_GROUP_OF[row.name].value
        assert {row.group_id for row in group_rows} == {g.value for g in ToolGroup}

    async def test_prunes_stale_rows(self, sqlite_session_factory, monkeypatch):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)

        # A stale row for a tool no longer in the registry, and a stale
        # group no longer in the taxonomy.
        async with sqlite_session_factory() as session:
            store = PostgresToolCatalogStore(session)
            await store.upsert(
                name="_gone", group_id="math", description="x", schema_json={}, embedding=[1.0]
            )
        async with sqlite_session_factory() as session:
            group_store = PostgresToolGroupCatalogStore(session)
            await group_store.upsert(group_id="_gone", description="x", embedding=[1.0])

        async def none_embed(_text: str):
            return None

        result = await sync_tool_catalog(embed=none_embed)
        assert result.tools_pruned == 1
        assert result.groups_pruned == 1
