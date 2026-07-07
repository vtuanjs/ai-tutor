"""Keeps the Layer-2 tool catalog (`storages.postgres.AiTool`) in sync with
the in-code raw-tool registry.

Why this exists: the 2-layer router selects tools with a `group_id`-filtered,
embedding-ranked SQL query over `ai_tools`, but the executable tools live in
code (`ai_tutor.tools.TOOL_REGISTRY`) — a Python callable can't be persisted.
So the catalog is a discovery index *over* the code that has to be rebuilt
whenever a tool's name/description/grouping changes. `sync_tool_catalog`
walks every raw tool, embeds its discovery text, and upserts one catalog row
per tool (pruning rows for tools deleted from the code). Run it via `just
sync-tools` (or `python -m ai_tutor.tools.catalog`) after adding/editing a
tool — it needs the embedding model (`ai_gateway.embeddings.embed_text`,
Ollama by default) and Postgres reachable, so it's an ops step, never part
of the request path or the offline test suite.

Embedding is best-effort per tool: a row is still upserted with a `None`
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
from ai_tutor.tools import RAW_TOOLS_BY_GROUP
from storages.providers import get_tool_catalog_store

logger = logging.getLogger(__name__)


class CatalogSyncResult(BaseModel):
    """Outcome of a catalog sync — `upserted` rows written, `embedded` of
    those that got a real (non-`None`) embedding, `pruned` stale rows
    removed."""

    upserted: int
    embedded: int
    pruned: int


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


async def sync_tool_catalog(embed=embed_text) -> CatalogSyncResult:
    """Upsert one `AiTool` row per raw tool (tagged with its `ToolGroup`
    `group_id`), then prune rows for tools no longer in the code. `embed` is
    injectable so tests can supply a deterministic stub instead of calling a
    real embedding model."""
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
    return CatalogSyncResult(upserted=len(names), embedded=embedded, pruned=pruned)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = asyncio.run(sync_tool_catalog())
    logger.info(
        "tool catalog synced: %d upserted (%d embedded), %d pruned",
        result.upserted,
        result.embedded,
        result.pruned,
    )
