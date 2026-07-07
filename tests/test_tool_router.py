"""Tests for the 2-layer tool router: RouterModule (Layer 1) and ToolRouter's
select_tools orchestration (Layer 1 + Layer 2), plus a flow-level check that
routing narrows the bound tools. Gateway, embeddings, and catalog store are
all stubbed — no real models, DB, or network."""

from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ai_gateway import GatewayError
from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.flows.tutor_flow import TutorFlow
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_tutor.modules.router import (
    RouterInput,
    RouterModule,
    RouterOutput,
    ToolGroupChoice,
    default_router_config,
)
from ai_tutor.settings import TutorSettings
from ai_tutor.tool_names import GroupToolName
from ai_tutor.tools.router import ToolRouter


class ScriptedGateway:
    """Returns scripted replies in order; records each call's kwargs."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def _embed(_text: str):
    return [1.0, 0.0]


def _catalog_provider(names):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, group_id, embedding, limit):
                return list(names)[:limit]

        yield _Store()

    return cm


def _boom_catalog_provider():
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, group_id, embedding, limit):
                raise RuntimeError("db down")

        yield _Store()

    return cm


@pytest.fixture
def routing_enabled(monkeypatch):
    """Force known routing settings (defaults: enabled, limit 5) so a
    developer's .env can't flip TOOL_ROUTING_ENABLED under the tests."""
    settings = TutorSettings(_env_file=None)
    monkeypatch.setattr("ai_tutor.tools.router.get_tutor_settings", lambda: settings)
    return settings


def _stub_layer2(monkeypatch, names):
    monkeypatch.setattr("ai_tutor.tools.router.embed_text", _embed)
    monkeypatch.setattr("ai_tutor.tools.router.get_tool_catalog_store", _catalog_provider(names))


class TestSelectTools:
    async def test_routing_disabled_returns_none(self, monkeypatch):
        settings = TutorSettings(_env_file=None, tool_routing_enabled=False)
        monkeypatch.setattr("ai_tutor.tools.router.get_tutor_settings", lambda: settings)
        gw = ScriptedGateway([])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None
        assert gw.calls == []  # no router call when disabled

    async def test_raw_tool_names_are_not_routable(self, routing_enabled):
        gw = ScriptedGateway([])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=["calculate", "solve_equation"]
        )
        assert result is None
        assert gw.calls == []  # short-circuits before any router call

    async def test_happy_path_narrows_and_appends_escalation(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="math")])
        tools = await ToolRouter(gateway=gw).select_tools(
            query="is 7 prime?",
            allowed_tool_names=[GroupToolName.MATH, GroupToolName.ESCALATION],
        )
        names = [t.name for t in tools]
        assert names == ["is_prime", GroupToolName.ESCALATION]

    async def test_no_escalation_appended_when_not_granted(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="math")])
        tools = await ToolRouter(gateway=gw).select_tools(
            query="is 7 prime?", allowed_tool_names=[GroupToolName.MATH]
        )
        assert [t.name for t in tools] == ["is_prime"]

    async def test_low_confidence_falls_back(self, routing_enabled, monkeypatch):
        # Router picks a group but flags low confidence (a hard problem it
        # only superficially fit into math) → fall back to configured tools.
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="hard", group_id="math", confidence=0.2)])
        result = await ToolRouter(gateway=gw).select_tools(
            query="derive a closed form for a 3xn domino tiling",
            allowed_tool_names=[GroupToolName.MATH, GroupToolName.ESCALATION],
        )
        assert result is None

    async def test_high_confidence_routes(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="clear", group_id="math", confidence=0.95)])
        tools = await ToolRouter(gateway=gw).select_tools(
            query="is 7 prime?", allowed_tool_names=[GroupToolName.MATH]
        )
        assert [t.name for t in tools] == ["is_prime"]

    async def test_null_group_falls_back(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id=None)])
        result = await ToolRouter(gateway=gw).select_tools(
            query="what is a prime?", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None

    async def test_hallucinated_group_id_falls_back(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="astrology")])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None

    async def test_empty_retrieval_falls_back(self, routing_enabled, monkeypatch):
        _stub_layer2(monkeypatch, [])
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="math")])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None

    async def test_catalog_error_falls_back(self, routing_enabled, monkeypatch):
        monkeypatch.setattr("ai_tutor.tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "ai_tutor.tools.router.get_tool_catalog_store", _boom_catalog_provider()
        )
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="math")])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None

    async def test_router_gateway_error_falls_back(self, routing_enabled):
        gw = ScriptedGateway([GatewayError("no tool-capable model")])
        result = await ToolRouter(gateway=gw).select_tools(
            query="q", allowed_tool_names=[GroupToolName.MATH]
        )
        assert result is None


class TestRouterModule:
    def test_render_input_lists_taxonomy_and_query(self):
        module = RouterModule(default_router_config(None), gateway=ScriptedGateway([]))
        text = module.render_input(
            RouterInput(
                query="is 7 prime?",
                groups=[ToolGroupChoice(group_id="math", description="numbers and equations")],
            )
        )
        assert "- math: numbers and equations" in text
        assert "is 7 prime?" in text

    async def test_run_returns_chosen_group(self):
        gw = ScriptedGateway([RouterOutput(reasoning="r", group_id="math")])
        module = RouterModule(default_router_config(None), gateway=gw)
        out = await module.run(
            RouterInput(query="q", groups=[ToolGroupChoice(group_id="math", description="d")])
        )
        assert out.group_id == "math"


class TestFlowIntegration:
    async def test_chat_binds_only_the_routed_raw_tools(self, routing_enabled, monkeypatch):
        # Router picks math, catalog returns is_prime → the tool-loop call must
        # bind [is_prime, escalation], NOT the full set of group tools.
        _stub_layer2(monkeypatch, ["is_prime"])
        gw = ScriptedGateway(
            [
                RouterOutput(reasoning="r", group_id="math"),
                AIMessage(content="done"),
            ]
        )
        state = TutorState(
            routing_command=RoutingCommand.CHAT,
            messages=[HumanMessage(content="is 7 prime?")],
        )
        context = TutorContext(
            chat_tool_names=[
                GroupToolName.MATH,
                GroupToolName.PHYSICS,
                GroupToolName.ESCALATION,
            ]
        )
        await TutorFlow(state, context, gateway=gw).chat_reply()

        # calls[0] = router (no tools bound); calls[1] = tool-loop round 0.
        assert "tools" not in gw.calls[0]
        bound = [t.name for t in gw.calls[1]["tools"]]
        assert "is_prime" in bound
        assert GroupToolName.ESCALATION in bound
        assert GroupToolName.MATH not in bound  # group tool replaced by raw tools
