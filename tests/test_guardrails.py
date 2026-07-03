"""Tests for the guardrail pipeline in TutorFlow (stub guardrails, wired in)."""

from langchain_core.messages import AIMessage, HumanMessage

from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.flows.tutor_flow import TutorFlow
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_tutor.guardrails import GUARDRAIL_REGISTRY, GuardrailVerdict, resolve_guardrails

from tests.test_tool_loop import ScriptedGateway


def make_flow(gateway, guardrail_names, message="hello"):
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content=message)]
    )
    context = TutorContext(chat_guardrail_names=list(guardrail_names))
    return TutorFlow(state, context, gateway=gateway)


class BlockingGuardrail:
    name = "blocking"

    async def check(self, text: str) -> GuardrailVerdict:
        return GuardrailVerdict(allowed=False, text=text, reason="test block")


class RewritingGuardrail:
    name = "rewriting"

    async def check(self, text: str) -> GuardrailVerdict:
        return GuardrailVerdict(allowed=True, text=text.replace("Alice", "<STUDENT_NAME_1>"))


async def test_default_stub_guardrails_pass_through():
    gateway = ScriptedGateway([AIMessage(content="reply")])
    flow = make_flow(gateway, ["pii_redactor", "prompt_injection_filter"])
    replies = await flow.chat_reply()
    assert replies[-1].content == "reply"
    # Message reached the model unchanged.
    assert gateway.calls[0]["messages"][-1].content == "hello"


async def test_blocking_guardrail_refuses_without_model_call(monkeypatch):
    monkeypatch.setitem(GUARDRAIL_REGISTRY, "blocking", BlockingGuardrail())
    gateway = ScriptedGateway([])
    replies = await make_flow(gateway, ["blocking"]).chat_reply()
    assert "can't help" in replies[0].content
    assert gateway.calls == []  # no tokens spent


async def test_rewriting_guardrail_transforms_input(monkeypatch):
    monkeypatch.setitem(GUARDRAIL_REGISTRY, "rewriting", RewritingGuardrail())
    gateway = ScriptedGateway([AIMessage(content="reply")])
    flow = make_flow(gateway, ["rewriting"], message="My name is Alice")
    await flow.chat_reply()
    assert gateway.calls[0]["messages"][-1].content == "My name is <STUDENT_NAME_1>"


def test_registry_and_resolution():
    assert {"pii_redactor", "prompt_injection_filter"} <= set(GUARDRAIL_REGISTRY)
    assert resolve_guardrails(["pii_redactor", "unknown"]) == [GUARDRAIL_REGISTRY["pii_redactor"]]
    assert resolve_guardrails(None) == []
