"""Layer-2 orchestration for the 2-layer tool router: turn a query + the tool
groups a task is allowed to use into the concrete set of tools to bind for
that call.

This replaces the old "bind every domain's sub-agent group tool" approach.
Instead of paying a second LLM loop per group tool (`ToolGroupAgent`), the
master LLM is handed the *actual* raw tools for the one relevant group,
selected by:

  Layer 1 (`RouterModule`)  — a cheap classifier picks one `ToolGroup`.
  Layer 2 (`ToolCatalogStore`) — a `group_id`-filtered, embedding-ranked SQL
      query returns that group's top-`tool_retrieval_limit` tools for the
      query; their names resolve back to live tools via `TOOL_REGISTRY`.

`select_tools` returns `None` — meaning "the caller should bind its
configured tools unchanged" — on *any* uncertainty: routing disabled, the
task grants no routable groups (e.g. raw tool names, or none), the router
picks nothing, an empty/unsynced catalog, or a DB/embedding failure. So an
un-synced deployment keeps working exactly as before (it just pays one router
call and falls back), and there is never a path where routing silently
removes a task's tools. On the happy path it appends the escalation group
tool (if the task was granted it) so the model can still escalate when none
of the narrowed raw tools fit — mirroring escalation's catch-all role.
"""

import logging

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
from storages.providers import get_tool_catalog_store

logger = logging.getLogger(__name__)


class ToolRouter:
    """Selects the tools to bind for one query via 2-layer routing. Holds the
    gateway so its Layer-1 `RouterModule` call shares the caller's gateway
    (and thus its stubs, in tests)."""

    def __init__(self, gateway: AIGateway | None = None):
        self.gateway = gateway or get_gateway()

    async def select_tools(
        self, *, query: str, allowed_tool_names: list[str]
    ) -> list[BaseTool] | None:
        """Return the narrowed tool set for `query`, or `None` to signal the
        caller to fall back to `resolve_tools(allowed_tool_names)`."""
        settings = get_tutor_settings()
        if not settings.tool_routing_enabled:
            return None
        allowed_groups = [
            GROUP_TOOL_NAME_TO_GROUP[name]
            for name in allowed_tool_names
            if name in GROUP_TOOL_NAME_TO_GROUP
        ]
        if not allowed_groups:
            # No routable group tools granted (e.g. raw tool names, or none) —
            # nothing to route over; bind what was configured.
            return None

        group = await self._classify(query, allowed_groups)
        if group is None:
            return None

        names = await self._retrieve(query, group)
        tools = resolve_tools(names)
        if not tools:
            return None

        if GroupToolName.ESCALATION in allowed_tool_names:
            escalation = TOOL_REGISTRY.get(GroupToolName.ESCALATION)
            if escalation is not None:
                tools = [*tools, escalation]
        return tools

    async def _classify(self, query: str, allowed_groups: list[ToolGroup]) -> ToolGroup | None:
        settings = get_tutor_settings()
        model_chain = settings.model_chain_for(TaskType.ROUTER, input_chars=len(query))
        module = RouterModule(default_router_config(model_chain), gateway=self.gateway)
        try:
            output = await module.run(
                RouterInput(
                    query=query,
                    groups=[
                        ToolGroupChoice(group_id=g.value, description=TOOL_GROUP_DESCRIPTIONS[g])
                        for g in allowed_groups
                    ],
                )
            )
        except GatewayError as exc:
            logger.warning("tool router: classification unavailable, falling back: %s", exc)
            return None
        if not output.group_id:
            return None
        if output.confidence < settings.router_confidence_threshold:
            # Low-confidence classification (a hard/unusual/multi-domain
            # problem the router only superficially fit into one group) —
            # fall back to the task's full group-tool set incl. escalation,
            # rather than forcing that group's routine tools onto it.
            logger.debug(
                "tool router: low confidence %.2f < %.2f for group %r; falling back",
                output.confidence,
                settings.router_confidence_threshold,
                output.group_id,
            )
            return None
        # Validate the returned id against the groups actually offered — a
        # model may hallucinate an id outside the taxonomy.
        return {g.value: g for g in allowed_groups}.get(output.group_id)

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
