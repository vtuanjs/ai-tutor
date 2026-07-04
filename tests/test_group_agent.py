"""Tests for ToolGroupAgent's isolated tool loop, with the gateway stubbed."""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from ai_gateway import GatewayError
from ai_tutor.settings import TutorSettings
from ai_tutor.tools.group_agent import ToolGroupAgent, make_group_tool

MAX_GROUP_TOOL_ROUNDS = TutorSettings(_env_file=None).max_group_tool_rounds


class ScriptedGateway:
    """Returns the scripted replies in order; records each call's kwargs."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@tool
def double(n: int) -> str:
    """Double a number."""
    return str(n * 2)


def tool_call_message(name="double", args=None, call_id="call_1"):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args or {"n": 21}, "id": call_id}]
    )


def make_agent(gateway, tools=(double,)):
    return ToolGroupAgent(
        name="testgroup", tools=list(tools), system_prompt="You are a test group.", gateway=gateway
    )


async def test_final_answer_without_tool_calls():
    gateway = ScriptedGateway([AIMessage(content="plain reply")])
    result = await make_agent(gateway).run("hi")
    assert result == "plain reply"
    assert gateway.calls[0]["tools"] == [double]


async def test_tool_call_is_executed_and_fed_back():
    gateway = ScriptedGateway([tool_call_message(), AIMessage(content="42")])
    result = await make_agent(gateway).run("double 21")
    assert result == "42"
    # Second call saw the tool observation in its isolated message history.
    assert any(
        isinstance(m, ToolMessage) and m.content == "42" for m in gateway.calls[1]["messages"]
    )


async def test_unknown_tool_returns_error_observation_and_continues():
    gateway = ScriptedGateway([tool_call_message(name="not_a_tool"), AIMessage(content="done")])
    result = await make_agent(gateway).run("q")
    assert result == "done"
    tool_messages = [m for m in gateway.calls[1]["messages"] if isinstance(m, ToolMessage)]
    assert "unknown tool" in tool_messages[0].content


async def test_round_budget_exhausted_forces_final_answer_from_partial_results():
    gateway = ScriptedGateway(
        [tool_call_message(call_id=f"call_{i}") for i in range(MAX_GROUP_TOOL_ROUNDS)]
        + [AIMessage(content="synthesized from partial results")]
    )
    result = await make_agent(gateway).run("q")
    assert result == "synthesized from partial results"
    assert len(gateway.calls) == MAX_GROUP_TOOL_ROUNDS + 1
    # The forced final call asks for a plain answer, not another tool round.
    assert "tools" not in gateway.calls[-1]
    # It still sees every tool observation gathered across the exhausted rounds.
    tool_messages = [m for m in gateway.calls[-1]["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == MAX_GROUP_TOOL_ROUNDS


async def test_round_budget_exhausted_and_final_call_fails_returns_error_string():
    gateway = ScriptedGateway(
        [tool_call_message(call_id=f"call_{i}") for i in range(MAX_GROUP_TOOL_ROUNDS)]
        + [GatewayError("no model available")]
    )
    result = await make_agent(gateway).run("q")
    assert result.startswith("Error:")
    assert "budget" in result


async def test_gateway_error_returns_error_string_not_raise():
    gateway = ScriptedGateway([GatewayError("no model available")])
    result = await make_agent(gateway).run("q")
    assert result.startswith("Error:")
    assert "unavailable" in result


async def test_make_group_tool_wraps_agent_run():
    gateway = ScriptedGateway([AIMessage(content="wrapped reply")])
    wrapped = make_group_tool("my_group_agent", "does things", make_agent(gateway))
    assert wrapped.name == "my_group_agent"
    assert wrapped.description == "does things"
    assert await wrapped.ainvoke({"query": "hi"}) == "wrapped reply"
