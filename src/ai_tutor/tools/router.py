"""2-layer orchestration for the tool router: turn a query + the tool groups
a task is allowed to use into the concrete set of tools to bind for that
call.

There is no per-domain sub-agent to fall back to (`ai_tutor.tools.
group_agent`'s `ToolGroupAgent` was removed; see that module's docstring) —
`select_tools` always returns a `ToolSelection` (tools to bind, plus an
optional notice for the model), chosen by:

  Layer 1a (`storages.postgres.AiToolGroup`, via `ToolGroupCatalogStore`) —
      embeds the query and runs a `group_id IN (allowed groups)`-filtered,
      embedding-ranked SQL query, narrowing to `group_retrieval_limit`
      candidate `ToolGroup`s.
  Layer 1b (`RouterModule`) — an LLM call that confirms (or rejects) one
      candidate from that narrowed list, with a self-rated confidence.
  Layer 2 (`ToolCatalogStore`) — once a group is confirmed, a
      `group_id`-filtered, embedding-ranked SQL query over `ai_tools`
      returns that group's top-`tool_retrieval_limit` raw tools, resolved
      back to live tools via `TOOL_REGISTRY` and bound *directly* to the
      master LLM.

Two degraded outcomes, both still returning a *usable* `ToolSelection` —
never nothing, never a broad rebind of every domain's tools:

  - No group found (Layer 1a returns no candidates — unsynced/empty group
    catalog, embedding/DB error, or genuinely nothing close — or Layer 1b
    rejects every candidate: null id, hallucinated id, confidence below
    `router_confidence_threshold`, or a gateway error) — bind only
    `escalation_tools_agent`, with `CATEGORY_NOT_SUPPORTED_NOTICE` injected
    into the model's context so it knows why no domain tool is available.
  - Group found but Layer 2 finds nothing (empty/unsynced tool catalog,
    embedding/DB error) — bind only `escalation_tools_agent`, no notice
    needed (its presence is the signal: use it if exact computation is
    still required, otherwise answer directly).

`escalation_tools_agent` is bound on *every* call, unconditionally — it is
no longer gated by whether the calling task's `TutorSettings.task_tools`
lists `GroupToolName.ESCALATION`.
"""

import logging
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.embeddings import embed_text
from ai_tutor.modules.router import (
    RouterInput,
    RouterModule,
    ToolGroupChoice,
    default_router_config,
)
from ai_tutor.settings import get_settings as get_tutor_settings
from ai_tutor.task_type import TaskType
from ai_tutor.tool_names import GroupToolName, ToolGroup
from ai_tutor.tools import (
    GROUP_TOOL_NAME_TO_GROUP,
    TOOL_GROUP_DESCRIPTIONS,
    TOOL_REGISTRY,
    resolve_tools,
)
from storages.providers import get_tool_catalog_store, get_tool_group_catalog_store

logger = logging.getLogger(__name__)

CATEGORY_NOT_SUPPORTED_NOTICE = (
    "Group/category not supported for this request — no specialized tool "
    "domain matches it. If exact computation is still needed, use "
    "escalation_tools_agent; otherwise answer directly."
)


@dataclass
class ToolSelection:
    """What `ToolRouter.select_tools` binds for one query: the tool list,
    plus an optional notice for the model when no domain tool group covers
    the request (see the module docstring)."""

    tools: list[BaseTool] = field(default_factory=list)
    notice: str | None = None


class ToolRouter:
    """Selects the tools to bind for one query via 2-layer routing. Holds the
    gateway so its Layer-1b `RouterModule` call shares the caller's gateway
    (and thus its stubs, in tests)."""

    def __init__(self, gateway: AIGateway | None = None):
        self.gateway = gateway or get_gateway()

    async def select_tools(self, *, query: str, allowed_tool_names: list[str]) -> ToolSelection:
        escalation = TOOL_REGISTRY[GroupToolName.ESCALATION]

        allowed_groups = [
            GROUP_TOOL_NAME_TO_GROUP[name]
            for name in allowed_tool_names
            if name in GROUP_TOOL_NAME_TO_GROUP
        ]
        if not allowed_groups:
            # No routable group tools granted (e.g. raw tool names, or
            # none) — nothing to route over; bind what was configured.
            return ToolSelection(tools=[*resolve_tools(allowed_tool_names), escalation])

        group = await self._classify(query, allowed_groups)
        if group is None:
            return ToolSelection(tools=[escalation], notice=CATEGORY_NOT_SUPPORTED_NOTICE)

        names = await self._retrieve(query, group)
        tools = resolve_tools(names)
        if not tools:
            # Layer 2 couldn't narrow within the matched group — rely on
            # escalation rather than binding the whole group unfiltered.
            return ToolSelection(tools=[escalation])

        return ToolSelection(tools=[*tools, escalation])

    async def _classify(self, query: str, allowed_groups: list[ToolGroup]) -> ToolGroup | None:
        candidates = await self._retrieve_group_candidates(query, allowed_groups)
        if not candidates:
            return None

        settings = get_tutor_settings()
        model_chain = settings.model_chain_for(TaskType.ROUTER, input_chars=len(query))
        module = RouterModule(default_router_config(model_chain), gateway=self.gateway)
        try:
            output = await module.run(
                RouterInput(
                    query=query,
                    groups=[
                        ToolGroupChoice(group_id=g.value, description=TOOL_GROUP_DESCRIPTIONS[g])
                        for g in candidates
                    ],
                )
            )
        except GatewayError as exc:
            logger.warning("tool router: confirmation unavailable, group not found: %s", exc)
            return None
        if not output.group_id:
            return None
        if output.confidence < settings.router_confidence_threshold:
            logger.debug(
                "tool router: low confidence %.2f < %.2f for group %r; group not found",
                output.confidence,
                settings.router_confidence_threshold,
                output.group_id,
            )
            return None
        # Validate the returned id against the candidates actually offered —
        # a model may hallucinate an id outside that set.
        return {g.value: g for g in candidates}.get(output.group_id)

    async def _retrieve_group_candidates(
        self, query: str, allowed_groups: list[ToolGroup]
    ) -> list[ToolGroup]:
        settings = get_tutor_settings()
        try:
            embedding = await embed_text(query)
            async with get_tool_group_catalog_store() as store:
                names = await store.retrieve(
                    allowed_group_ids=[g.value for g in allowed_groups],
                    embedding=embedding,
                    limit=settings.group_retrieval_limit,
                )
        except Exception as exc:  # noqa: BLE001 — best-effort; degrade to "not found"
            logger.warning("tool router: group catalog retrieval failed: %s", exc)
            return []
        by_value = {g.value: g for g in allowed_groups}
        return [by_value[name] for name in names if name in by_value]

    async def _retrieve(self, query: str, group: ToolGroup) -> list[str]:
        settings = get_tutor_settings()
        try:
            embedding = await embed_text(query)
            async with get_tool_catalog_store() as store:
                return await store.retrieve(
                    group_id=group.value,
                    embedding=embedding,
                    limit=settings.tool_retrieval_limit,
                )
        except Exception as exc:  # noqa: BLE001 — best-effort; degrade to caller fallback
            logger.warning("tool router: catalog retrieval failed, falling back: %s", exc)
            return []
