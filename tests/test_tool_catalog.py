"""Tests for the Layer-2 tool catalog: PostgresToolCatalogStore's
group-scoped retrieval, which ranks each tool by the MAX similarity across
its `ai_tool_exemplars` rows (not a single description vector), plus
upsert/replace_exemplars/prune, and the `sync_tool_catalog` job that
populates it from the in-code registry. In-memory SQLite, stubbed embeddings
— no real Postgres, no network, same rule the rest of the storage-layer
tests follow (so retrieval exercises the Python brute-force path, not
pgvector)."""

from contextlib import asynccontextmanager

import pytest
from sqlmodel import select

from ai_tutor.tool_names import ToolGroup
from ai_tutor.tools import RAW_TOOLS_BY_GROUP, TOOL_GROUP_DESCRIPTIONS, TOOL_GROUP_OF
from ai_tutor.tools.catalog import (
    _dedup,
    sync_tool_catalog,
    tool_discovery_text,
    tool_schema_json,
)
from storages.postgres import (
    AiTool,
    AiToolExemplar,
    AiToolGroup,
    PostgresToolCatalogStore,
    PostgresToolGroupCatalogStore,
)


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresToolCatalogStore(session)


async def _seed(store):
    # Two math tools and one text tool; each ranked by its exemplar vector.
    await store.upsert(
        name="add", group_id="math", description="add", schema_json={}, embedding=None
    )
    await store.replace_exemplars(
        tool_name="add", group_id="math", exemplars=[("add", [1.0, 0.0, 0.0])]
    )
    await store.upsert(
        name="mul", group_id="math", description="mul", schema_json={}, embedding=None
    )
    await store.replace_exemplars(
        tool_name="mul", group_id="math", exemplars=[("mul", [0.0, 1.0, 0.0])]
    )
    await store.upsert(
        name="upper", group_id="text", description="upper", schema_json={}, embedding=None
    )
    await store.replace_exemplars(
        tool_name="upper", group_id="text", exemplars=[("upper", [1.0, 0.0, 0.0])]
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
        await store.replace_exemplars(tool_name="noemb", group_id="math", exemplars=[("x", None)])
        names = await store.retrieve(group_id="math", embedding=[0.9, 0.1, 0.0], limit=5)
        assert "noemb" not in names

    async def test_ranked_by_max_similarity_across_exemplars(self, store):
        # 'calc' has a far and a near exemplar; it wins on the near one (MAX,
        # not average) over 'other' whose single exemplar is only middling.
        await store.upsert(
            name="calc", group_id="math", description="c", schema_json={}, embedding=None
        )
        await store.replace_exemplars(
            tool_name="calc",
            group_id="math",
            exemplars=[("far", [0.0, 1.0, 0.0]), ("near", [1.0, 0.0, 0.0])],
        )
        await store.upsert(
            name="other", group_id="math", description="o", schema_json={}, embedding=None
        )
        await store.replace_exemplars(
            tool_name="other", group_id="math", exemplars=[("mid", [0.6, 0.6, 0.0])]
        )
        names = await store.retrieve(group_id="math", embedding=[1.0, 0.0, 0.0], limit=5)
        assert names[0] == "calc"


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


class TestReplaceExemplars:
    async def test_overwrites_prior_exemplars(self, store, sqlite_session_factory):
        await store.upsert(
            name="add", group_id="math", description="add", schema_json={}, embedding=None
        )
        await store.replace_exemplars(
            tool_name="add", group_id="math", exemplars=[("a", [1.0]), ("b", None)]
        )
        embedded = await store.replace_exemplars(
            tool_name="add", group_id="math", exemplars=[("c", [1.0])]
        )
        assert embedded == 1  # only the non-None embedding counts
        async with sqlite_session_factory() as session:
            rows = (
                await session.exec(select(AiToolExemplar).where(AiToolExemplar.tool_name == "add"))
            ).all()
        assert {r.exemplar_text for r in rows} == {"c"}


class TestPrune:
    async def test_deletes_rows_not_in_keep(self, store, sqlite_session_factory):
        await _seed(store)
        deleted = await store.prune(["add"])
        assert deleted == 2
        async with sqlite_session_factory() as session:
            remaining = {r.name for r in (await session.exec(select(AiTool))).all()}
            # A pruned tool's exemplars go too, so retrieval can't rank a
            # tool no longer in the registry.
            exemplar_tools = {
                r.tool_name for r in (await session.exec(select(AiToolExemplar))).all()
            }
        assert remaining == {"add"}
        assert exemplar_tools == {"add"}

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
        assert result.tools_pruned == 0
        # Every tool gets at least its discovery-text exemplar embedded.
        assert result.tool_exemplars_embedded >= total_tools
        assert result.groups_upserted == len(TOOL_GROUP_DESCRIPTIONS)
        assert result.groups_pruned == 0
        # Every group gets at least its description exemplar embedded.
        assert result.group_exemplars_embedded >= len(TOOL_GROUP_DESCRIPTIONS)

        async with sqlite_session_factory() as session:
            rows = (await session.exec(select(AiTool))).all()
            group_rows = (await session.exec(select(AiToolGroup))).all()
            exemplar_rows = (await session.exec(select(AiToolExemplar))).all()
        assert len(rows) == total_tools
        # Every row is tagged with the group its tool belongs to.
        for row in rows:
            assert row.group_id == TOOL_GROUP_OF[row.name].value
        assert {row.group_id for row in group_rows} == {g.value for g in ToolGroup}
        # Every tool has at least one exemplar row (its discovery text).
        assert {r.tool_name for r in exemplar_rows} == {r.name for r in rows}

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


class TestSyncVersioning:
    async def test_second_sync_skips_all_unchanged_domains(
        self, sqlite_session_factory, monkeypatch
    ):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)
        calls = {"n": 0}

        async def counting_embed(text: str):
            calls["n"] += 1
            return [1.0, 0.0, 0.0]

        total_tools = sum(len(tools) for tools in RAW_TOOLS_BY_GROUP.values())

        first = await sync_tool_catalog(embed=counting_embed)
        assert first.tools_skipped == 0
        assert first.groups_skipped == 0
        assert calls["n"] > 0  # embedded on the first run

        calls["n"] = 0
        second = await sync_tool_catalog(embed=counting_embed)
        # Every tool and group hash matches now → skip them all, embed nothing.
        assert second.tools_skipped == total_tools
        assert second.groups_skipped == len(TOOL_GROUP_DESCRIPTIONS)
        assert calls["n"] == 0
        assert second.tool_exemplars_embedded == 0
        assert second.group_exemplars_embedded == 0

        # The exemplars from the first run are still there (not pruned).
        async with sqlite_session_factory() as session:
            assert (await session.exec(select(AiToolExemplar))).all()

    async def test_changing_one_tool_hash_resyncs_only_it(
        self, sqlite_session_factory, monkeypatch
    ):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)

        async def fake_embed(text: str):
            return [1.0, 0.0, 0.0]

        await sync_tool_catalog(embed=fake_embed)  # everything at its code hash

        total_tools = sum(len(tools) for tools in RAW_TOOLS_BY_GROUP.values())
        changed_tool = RAW_TOOLS_BY_GROUP[ToolGroup.MATH][0].name

        from ai_tutor.tools.catalog import tool_content_hash as real_hash

        def changed(tool):
            base = real_hash(tool)
            return base + "-changed" if tool.name == changed_tool else base

        monkeypatch.setattr("ai_tutor.tools.catalog.tool_content_hash", changed)
        result = await sync_tool_catalog(embed=fake_embed)
        # Only one tool's hash changed → every other tool and every group skipped.
        assert result.tools_skipped == total_tools - 1
        assert result.tools_upserted == 1
        assert result.groups_skipped == len(TOOL_GROUP_DESCRIPTIONS)
        assert result.tool_exemplars_embedded > 0  # the changed tool re-embedded

    async def test_changing_one_group_hash_resyncs_only_it(
        self, sqlite_session_factory, monkeypatch
    ):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)

        async def fake_embed(text: str):
            return [1.0, 0.0, 0.0]

        await sync_tool_catalog(embed=fake_embed)

        total_tools = sum(len(tools) for tools in RAW_TOOLS_BY_GROUP.values())

        from ai_tutor.tools.catalog import group_content_hash as real_hash

        def changed(group):
            base = real_hash(group)
            return base + "-changed" if group is ToolGroup.MATH else base

        monkeypatch.setattr("ai_tutor.tools.catalog.group_content_hash", changed)
        result = await sync_tool_catalog(embed=fake_embed)
        # Only MATH's group hash changed → no tool re-syncs, only that group.
        assert result.tools_skipped == total_tools
        assert result.groups_skipped == len(TOOL_GROUP_DESCRIPTIONS) - 1
        assert result.groups_upserted == 1

    async def test_force_rebuilds_everything(self, sqlite_session_factory, monkeypatch):
        _patch_catalog_providers(monkeypatch, sqlite_session_factory)

        async def fake_embed(text: str):
            return [1.0, 0.0, 0.0]

        await sync_tool_catalog(embed=fake_embed)
        result = await sync_tool_catalog(embed=fake_embed, force=True)
        assert result.tools_skipped == 0
        assert result.groups_skipped == 0
        assert result.tool_exemplars_embedded > 0


class TestDedup:
    def test_drops_duplicates_and_blanks_preserving_order(self):
        assert _dedup(["a", "b", "a", "  ", "c", "b"]) == ["a", "b", "c"]
