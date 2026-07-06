"""Tests for ToolGroupAgent's isolated tool loop, with the gateway stubbed."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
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


async def test_no_tool_call_is_nudged_once_before_accepted_as_final():
    # A no-tool-call reply is nudged once (model asked to retry with a tool)
    # before a second no-tool-call reply is accepted as final — guards
    # against a weak model bailing into plain text against its own system
    # prompt's "always call your tools" instruction.
    gateway = ScriptedGateway(
        [AIMessage(content="I cannot help"), AIMessage(content="plain reply")]
    )
    result = await make_agent(gateway).run("hi")
    assert result == "plain reply"
    assert len(gateway.calls) == 2
    assert gateway.calls[0]["tools"] == [double]
    assert gateway.calls[1]["tools"] == [double]
    nudge = gateway.calls[1]["messages"][-1]
    assert isinstance(nudge, HumanMessage)
    assert "must answer by calling" in nudge.content


async def test_no_tool_call_nudge_recovers_a_tool_call():
    gateway = ScriptedGateway(
        [AIMessage(content="I cannot help"), tool_call_message(), AIMessage(content="42")]
    )
    result = await make_agent(gateway).run("double 21")
    assert result == "42"
    assert len(gateway.calls) == 3


async def test_wrong_tool_call_then_giveup_is_nudged_and_recovers():
    # Mirrors an observed real failure: the model calls a tool with
    # mismatched/missing args (a validation error, not a successful result),
    # then gives up in plain text on the next round instead of retrying with
    # the right call — nothing has *succeeded* yet, so this must still nudge,
    # not just "no tool call at all" on the very first round.
    gateway = ScriptedGateway(
        [
            tool_call_message(args={"wrong_arg": 1}),  # missing required 'n' -> validation error
            AIMessage(content="I cannot do this"),
            tool_call_message(),
            AIMessage(content="42"),
        ]
    )
    result = await make_agent(gateway).run("double 21")
    assert result == "42"
    assert len(gateway.calls) == 4
    nudge = gateway.calls[2]["messages"][-1]
    assert isinstance(nudge, HumanMessage)
    assert "must answer by calling" in nudge.content


async def test_no_tool_call_after_a_successful_result_is_not_nudged():
    gateway = ScriptedGateway([tool_call_message(), AIMessage(content="42")])
    result = await make_agent(gateway).run("double 21")
    assert result == "42"
    assert len(gateway.calls) == 2


async def test_tool_call_is_executed_and_fed_back():
    gateway = ScriptedGateway([tool_call_message(), AIMessage(content="42")])
    result = await make_agent(gateway).run("double 21")
    assert result == "42"
    # Second call saw the tool observation in its isolated message history.
    assert any(
        isinstance(m, ToolMessage) and m.content == "42" for m in gateway.calls[1]["messages"]
    )


async def test_unknown_tool_returns_error_observation_and_continues():
    gateway = ScriptedGateway(
        [
            tool_call_message(name="not_a_tool"),
            AIMessage(content="giving up"),
            AIMessage(content="done"),
        ]
    )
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
    gateway = ScriptedGateway([tool_call_message(), AIMessage(content="wrapped reply")])
    wrapped = make_group_tool("my_group_agent", "does things", make_agent(gateway))
    assert wrapped.name == "my_group_agent"
    assert wrapped.description == "does things"
    assert await wrapped.ainvoke({"query": "hi"}) == "wrapped reply"
