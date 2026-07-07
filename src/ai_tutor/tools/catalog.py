"""Keeps the Layer-1 group catalog (`storages.postgres.AiToolGroup`) and the
Layer-2 tool catalog (`storages.postgres.AiTool`) in sync with the in-code
tool registry and `ToolGroup` taxonomy.

Why this exists: the 2-layer router narrows a query first by embedding
search over the group exemplars (Layer 1a), then over the confirmed group's
tool exemplars (Layer 2) — but the executable tools live in code
(`ai_tutor.tools.TOOL_REGISTRY`), and the taxonomy text/example queries
(`TOOL_GROUP_DESCRIPTIONS`, `GROUP_EXEMPLARS`, `TOOL_EXEMPLARS`) live in code
too — neither a callable nor a plain constant is persisted directly. So the
catalogs (and their exemplar tables) are discovery indexes *over* the code
that have to be rebuilt whenever a tool's name/description/grouping, a
group's description, or an exemplar set changes. `sync_tool_catalog` walks
every raw tool and every `ToolGroup`, upserts the parent metadata row, and
rewrites its exemplar rows — each exemplar being an example query embedded on
its own (retrieval ranks a tool/group by MAX similarity across them). Run it
via `just sync-tools` (or `python -m ai_tutor.tools.catalog`) after
adding/editing a tool, a group description, or an exemplar set — it needs the
embedding model (`ai_gateway.embeddings.embed_text`) and Postgres reachable,
so it's an ops step, never part of the request path or the offline test
suite.

Exemplars are authored in code (`TOOL_EXEMPLARS`/`GROUP_EXEMPLARS`), reviewed
in PRs like any other change — a developer (with an AI coding assistant)
writes the example queries directly rather than a runtime step generating
them, so sync stays dependency-free of any chat model.

Embedding is best-effort per row: an exemplar is still stored with a `None`
embedding when the model is unavailable, so a later sync (once embeddings
work) fills it in — the retriever simply skips null-embedding rows until
then.
"""

import argparse
import asyncio
import hashlib
import json
import logging

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from ai_gateway.embeddings import embed_text
from ai_tutor.tools import (
    GROUP_EXEMPLARS,
    RAW_TOOLS_BY_GROUP,
    TOOL_EXEMPLARS,
    TOOL_GROUP_DESCRIPTIONS,
)
from storages.providers import get_tool_catalog_store, get_tool_group_catalog_store

logger = logging.getLogger(__name__)


class CatalogSyncResult(BaseModel):
    """Outcome of a catalog sync — parent `upserted`/`pruned` counts for each
    catalog (the tool catalog is Layer 2, the group catalog Layer 1), plus
    the number of *exemplar* rows that got a real (non-`None`) embedding.
    Retrieval ranks over the exemplar tables now, not the parent
    `embedding` columns, so `*_exemplars_embedded` is the meaningful
    coverage signal. Skips are per-row and independent: `tools_skipped`
    counts tools whose in-code `tool_content_hash` matched the stored
    `AiTool.content_hash`, `groups_skipped` counts groups whose
    `group_content_hash` matched the stored `AiToolGroup.catalog_hash` — each
    such row's (expensive) re-embedding was skipped entirely."""

    tools_upserted: int
    tools_pruned: int
    tool_exemplars_embedded: int
    tools_skipped: int
    groups_upserted: int
    groups_pruned: int
    group_exemplars_embedded: int
    groups_skipped: int


def tool_discovery_text(tool: BaseTool) -> str:
    """The tool's name plus its description (which, by this project's
    tool-design rule, *is* the selection prompt — it says exactly when to use
    the tool). Embedded as the tool's implicit exemplar so a tool with no
    hand-authored `TOOL_EXEMPLARS` entry is still retrievable by
    description alone, rather than invisible."""
    return f"{tool.name}\n{tool.description}"


def tool_exemplar_texts(tool: BaseTool) -> list[str]:
    """A tool's Layer-2 exemplar set: its discovery text (always present, the
    graceful-degradation floor) plus any hand-authored `TOOL_EXEMPLARS`
    example queries."""
    return [tool_discovery_text(tool), *TOOL_EXEMPLARS.get(tool.name, [])]


def group_exemplar_texts(group, description: str) -> list[str]:
    """A group's Layer-1a exemplar set: its `TOOL_GROUP_DESCRIPTIONS` text
    (always present) plus any hand-authored `GROUP_EXEMPLARS` example
    queries."""
    return [description, *GROUP_EXEMPLARS.get(group, [])]


def tool_schema_json(tool: BaseTool) -> dict:
    """The tool's function-calling schema (OpenAI tool shape) — stored for
    reference/debugging; execution binds the live tool from `TOOL_REGISTRY`,
    not this JSON."""
    return convert_to_openai_tool(tool)


def _hash(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def tool_content_hash(tool: BaseTool) -> str:
    """A stable digest of everything a sync would write and embed for one
    tool — its name, description, function-calling schema and exemplar set.
    This *is* the change signal: `_sync_tools` compares it against the stored
    `AiTool.content_hash` and leaves a tool untouched when its in-code content
    is byte-for-byte unchanged since its last sync, independently of its
    sibling tools. It replaces the old hand-bumped `CATALOG_VERSIONS`
    integer with a signal derived from the content itself, so editing a
    tool/exemplar takes effect on the next `just sync-tools` with nothing to
    remember to bump."""
    return _hash(
        {
            "name": tool.name,
            "description": tool.description,
            "schema": tool_schema_json(tool),
            "exemplars": tool_exemplar_texts(tool),
        }
    )


def group_content_hash(group) -> str:
    """A stable digest of a group's *group-level* content only — its
    description and exemplar set, NOT its tools (each tool is hashed and
    skipped independently via `tool_content_hash`). `_sync_groups` compares it
    against the stored `AiToolGroup.catalog_hash` to leave a group's Layer-1a
    exemplars untouched when its description/exemplars are unchanged."""
    return _hash(
        {
            "group": group.value,
            "exemplars": group_exemplar_texts(group, TOOL_GROUP_DESCRIPTIONS.get(group, "")),
        }
    )


def _dedup(texts: list[str]) -> list[str]:
    """Drop duplicate/blank exemplar strings while preserving first-seen order
    — a hand-authored exemplar can coincide with the discovery text, and
    there's no point embedding the same string twice."""
    seen: set[str] = set()
    out: list[str] = []
    for text in texts:
        key = text.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


async def _sync_tools(embed, force: bool) -> tuple[int, int, int, int]:
    # `keep_names` covers *every* tool (skipped ones included) so prune never
    # deletes a tool we deliberately left untouched; only tools whose content
    # hash changed are re-upserted and re-embedded.
    keep_names: list[str] = []
    upserted = 0
    skipped = 0
    exemplars_embedded = 0
    async with get_tool_catalog_store() as store:
        stored = {} if force else await store.get_content_hashes()
        for group, tools in RAW_TOOLS_BY_GROUP.items():
            for tool in tools:
                keep_names.append(tool.name)
                content_hash = tool_content_hash(tool)
                if stored.get(tool.name) == content_hash:
                    skipped += 1
                    continue
                # Parent row holds only routing metadata now — retrieval ranks
                # over the exemplar table, so no parent embedding is computed.
                # The content hash is stamped on the row so the next run can
                # skip this tool until its content changes again.
                await store.upsert(
                    name=tool.name,
                    group_id=group.value,
                    description=tool.description,
                    schema_json=tool_schema_json(tool),
                    embedding=None,
                    content_hash=content_hash,
                )
                texts = _dedup(tool_exemplar_texts(tool))
                pairs = [(text, await embed(text)) for text in texts]
                exemplars_embedded += await store.replace_exemplars(
                    tool_name=tool.name, group_id=group.value, exemplars=pairs
                )
                upserted += 1
        pruned = await store.prune(keep_names)
    return upserted, exemplars_embedded, pruned, skipped


async def _sync_groups(embed, force: bool) -> tuple[int, int, int, int]:
    keep_ids: list[str] = []
    upserted = 0
    skipped = 0
    exemplars_embedded = 0
    async with get_tool_group_catalog_store() as store:
        stored = {} if force else await store.get_catalog_hashes()
        for group, description in TOOL_GROUP_DESCRIPTIONS.items():
            keep_ids.append(group.value)
            content_hash = group_content_hash(group)
            if stored.get(group.value) == content_hash:
                skipped += 1
                continue
            await store.upsert(group_id=group.value, description=description, embedding=None)
            texts = _dedup(group_exemplar_texts(group, description))
            pairs = [(text, await embed(text)) for text in texts]
            exemplars_embedded += await store.replace_exemplars(
                group_id=group.value, exemplars=pairs
            )
            # Stamp the content hash we just synced at, so the next run can skip
            # this group until its description/exemplars change again.
            await store.set_catalog_hash(group.value, content_hash)
            upserted += 1
        pruned = await store.prune(keep_ids)
    return upserted, exemplars_embedded, pruned, skipped


async def sync_tool_catalog(embed=embed_text, *, force: bool = False) -> CatalogSyncResult:
    """Upsert one `AiTool` row per raw tool and one `AiToolGroup` row per
    `ToolGroup`, rewrite their exemplar rows from the in-code
    `TOOL_EXEMPLARS`/`GROUP_EXEMPLARS` (+ discovery text), then prune rows no
    longer in the code. `embed` is injectable so tests can supply a
    deterministic stub instead of calling a real embedding model.

    Skips are per-row and independent: a tool whose stored
    `AiTool.content_hash` matches its current in-code `tool_content_hash`, or a
    group whose `AiToolGroup.catalog_hash` matches its `group_content_hash`, is
    **skipped** — no re-embedding — so an unchanged deploy does no embedding
    work. Editing a tool/exemplar/description changes that row's hash and
    re-syncs just that row automatically; `force=True` rebuilds everything
    regardless (pruning of removed tools/groups still runs either way)."""
    tools_upserted, tool_exemplars_embedded, tools_pruned, tools_skipped = await _sync_tools(
        embed, force
    )
    groups_upserted, group_exemplars_embedded, groups_pruned, groups_skipped = await _sync_groups(
        embed, force
    )
    return CatalogSyncResult(
        tools_upserted=tools_upserted,
        tools_pruned=tools_pruned,
        tool_exemplars_embedded=tool_exemplars_embedded,
        tools_skipped=tools_skipped,
        groups_upserted=groups_upserted,
        groups_pruned=groups_pruned,
        group_exemplars_embedded=group_exemplars_embedded,
        groups_skipped=groups_skipped,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Rebuild the tool-router catalogs from code.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild every domain even if its content hash is unchanged (otherwise "
        "unchanged domains are skipped).",
    )
    args = parser.parse_args()
    result = asyncio.run(sync_tool_catalog(force=args.force))
    logger.info(
        "tool catalog synced: %d upserted (%d exemplars embedded), %d pruned, %d skipped",
        result.tools_upserted,
        result.tool_exemplars_embedded,
        result.tools_pruned,
        result.tools_skipped,
    )
    logger.info(
        "group catalog synced: %d upserted (%d exemplars embedded), %d pruned, %d skipped",
        result.groups_upserted,
        result.group_exemplars_embedded,
        result.groups_pruned,
        result.groups_skipped,
    )
