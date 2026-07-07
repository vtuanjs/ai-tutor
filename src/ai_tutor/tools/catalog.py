"""Keeps the Layer-1 group catalog (`storages.postgres.AiToolGroup`) and the
Layer-2 tool catalog (`storages.postgres.AiTool`) in sync with the in-code
tool registry and `ToolGroup` taxonomy.

Why this exists: the 2-layer router narrows a query first by embedding
search over `ai_tool_groups` (Layer 1), then over `ai_tools` within the
confirmed group (Layer 2) — but the executable tools live in code
(`ai_tutor.tools.TOOL_REGISTRY`), and the group taxonomy text
(`TOOL_GROUP_DESCRIPTIONS`) lives in code too — neither a callable nor a
plain constant is persisted directly. So both catalogs are discovery
indexes *over* the code that have to be rebuilt whenever a tool's
name/description/grouping, or a group's description, changes.
`sync_tool_catalog` walks every raw tool and every `ToolGroup`, embeds their
discovery text, and upserts one catalog row each (pruning rows for
tools/groups removed from the code). Run it via `just sync-tools` (or
`python -m ai_tutor.tools.catalog`) after adding/editing a tool or changing
a group's description — it needs the embedding model
(`ai_gateway.embeddings.embed_text`, Ollama by default) and Postgres
reachable, so it's an ops step, never part of the request path or the
offline test suite.

Embedding is best-effort per row: a row is still upserted with a `None`
embedding when the model is unavailable, so a later sync (once embeddings
work) fills it in — the retriever simply skips null-embedding rows until
then.
"""

import asyncio
import logging

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from ai_gateway.embeddings import embed_text
from ai_tutor.tools import RAW_TOOLS_BY_GROUP, TOOL_GROUP_DESCRIPTIONS
from storages.providers import get_tool_catalog_store, get_tool_group_catalog_store

logger = logging.getLogger(__name__)


class CatalogSyncResult(BaseModel):
    """Outcome of a catalog sync — `upserted` rows written, `embedded` of
    those that got a real (non-`None`) embedding, `pruned` stale rows
    removed, each split between the tool catalog (Layer 2) and the group
    catalog (Layer 1)."""

    tools_upserted: int
    tools_embedded: int
    tools_pruned: int
    groups_upserted: int
    groups_embedded: int
    groups_pruned: int


def tool_discovery_text(tool: BaseTool) -> str:
    """The text embedded for semantic retrieval: the tool's name plus its
    description (which, by this project's tool-design rule, *is* the
    selection prompt — it says exactly when to use the tool), so a query is
    matched against how the tool is meant to be chosen."""
    return f"{tool.name}\n{tool.description}"


def tool_schema_json(tool: BaseTool) -> dict:
    """The tool's function-calling schema (OpenAI tool shape) — stored for
    reference/debugging; execution binds the live tool from `TOOL_REGISTRY`,
    not this JSON."""
    return convert_to_openai_tool(tool)


async def _sync_tools(embed) -> tuple[int, int, int]:
    names: list[str] = []
    embedded = 0
    async with get_tool_catalog_store() as store:
        for group, tools in RAW_TOOLS_BY_GROUP.items():
            for tool in tools:
                embedding = await embed(tool_discovery_text(tool))
                if embedding is not None:
                    embedded += 1
                await store.upsert(
                    name=tool.name,
                    group_id=group.value,
                    description=tool.description,
                    schema_json=tool_schema_json(tool),
                    embedding=embedding,
                )
                names.append(tool.name)
        pruned = await store.prune(names)
    return len(names), embedded, pruned


async def _sync_groups(embed) -> tuple[int, int, int]:
    group_ids: list[str] = []
    embedded = 0
    async with get_tool_group_catalog_store() as store:
        for group, description in TOOL_GROUP_DESCRIPTIONS.items():
            embedding = await embed(description)
            if embedding is not None:
                embedded += 1
            await store.upsert(group_id=group.value, description=description, embedding=embedding)
            group_ids.append(group.value)
        pruned = await store.prune(group_ids)
    return len(group_ids), embedded, pruned


async def sync_tool_catalog(embed=embed_text) -> CatalogSyncResult:
    """Upsert one `AiTool` row per raw tool and one `AiToolGroup` row per
    `ToolGroup`, then prune rows no longer in the code. `embed` is
    injectable so tests can supply a deterministic stub instead of calling a
    real embedding model."""
    tools_upserted, tools_embedded, tools_pruned = await _sync_tools(embed)
    groups_upserted, groups_embedded, groups_pruned = await _sync_groups(embed)
    return CatalogSyncResult(
        tools_upserted=tools_upserted,
        tools_embedded=tools_embedded,
        tools_pruned=tools_pruned,
        groups_upserted=groups_upserted,
        groups_embedded=groups_embedded,
        groups_pruned=groups_pruned,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = asyncio.run(sync_tool_catalog())
    logger.info(
        "tool catalog synced: %d upserted (%d embedded), %d pruned",
        result.tools_upserted,
        result.tools_embedded,
        result.tools_pruned,
    )
    logger.info(
        "group catalog synced: %d upserted (%d embedded), %d pruned",
        result.groups_upserted,
        result.groups_embedded,
        result.groups_pruned,
    )
