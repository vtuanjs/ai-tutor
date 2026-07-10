"""Tests for rolling-summary memory: agents.memory."""

from langchain_core.messages import AIMessage, HumanMessage

from agents.context import TutorContext
from agents.flows.tutor_flow import TutorFlow
from agents.memory import condense_history
from agents.state import RoutingCommand, TutorState
from modules.summary import SummaryOutput


class ScriptedGateway:
    """Same scripted-reply stub as test_tool_loop.py, reused here."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _turns(n):
    messages = []
    for i in range(n):
        messages.append(HumanMessage(content=f"question {i}"))
        messages.append(AIMessage(content=f"answer {i}"))
    return messages


class RaisingGateway:
    async def chat(self, messages, **kwargs):
        raise AssertionError("gateway must not be called below the keep_recent_turns threshold")


async def test_below_threshold_is_a_passthrough_with_no_gateway_call():
    messages = _turns(3)  # 6 messages, under the default keep_recent_turns=10
    summary, recent = await condense_history(
        messages, existing_summary="prior summary", gateway=RaisingGateway()
    )
    assert summary == "prior summary"
    assert recent == messages


async def test_summarizing_status_emitted_only_when_condensing(monkeypatch):
    import agents.memory as memory_module

    emitted = []
    monkeypatch.setattr(memory_module, "emit_status", lambda stage, **f: emitted.append(stage))

    # Below threshold: passthrough, no SUMMARIZING status.
    await condense_history(_turns(3), keep_recent_turns=10, gateway=RaisingGateway())
    assert emitted == []

    # Above threshold: a real summary call runs, so SUMMARIZING is emitted.
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])
    await condense_history(_turns(8), keep_recent_turns=10, gateway=gateway)
    assert emitted == [memory_module.StatusStage.SUMMARIZING]


async def test_above_threshold_condenses_older_messages_and_keeps_recent_verbatim():
    messages = _turns(8)  # 16 messages, keep_recent_turns=10
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])

    summary, recent = await condense_history(
        messages, keep_recent_turns=10, existing_summary=None, gateway=gateway
    )

    assert summary == "condensed"
    assert recent == messages[-10:]
    assert len(gateway.calls) == 1
    sent = gateway.calls[0]["messages"]
    # The human turn carries the rendered transcript of the condensed chunk.
    transcript = sent[-1].content
    assert "question 0" in transcript
    assert "answer 0" in transcript
    # Recent turns kept verbatim must not leak into what was condensed.
    assert "question 7" not in transcript


async def test_existing_summary_is_folded_into_the_module_call():
    messages = _turns(8)
    gateway = ScriptedGateway([SummaryOutput(summary="new summary")])

    summary, _ = await condense_history(
        messages, keep_recent_turns=10, existing_summary="old summary", gateway=gateway
    )

    assert summary == "new summary"
    sent = gateway.calls[0]["messages"]
    assert "old summary" in sent[-1].content


async def test_chat_reply_persists_summary_onto_state_when_condensed():
    long_history = _turns(8)
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=long_history)
    context = TutorContext()
    gateway = ScriptedGateway(
        [SummaryOutput(summary="rolled up"), AIMessage(content="final reply")]
    )
    flow = TutorFlow(state, context, gateway=gateway)

    replies = await flow.chat_reply()

    assert replies[-1].content == "final reply"
    assert state.chat_summary == "rolled up"
    # The final chat call must only see the summary + recent turns, not the
    # full 16-message history.
    final_call_messages = gateway.calls[-1]["messages"]
    assert any(
        isinstance(m, type(final_call_messages[0]))
        and getattr(m, "content", "") == "Conversation so far (summary):\nrolled up"
        for m in final_call_messages
    )


async def test_token_budget_condenses_even_under_the_turn_count_threshold():
    # Only 2 messages (well under keep_recent_turns=10), but one is huge —
    # the token-budget cap, not the turn-count cap, must trigger the fold.
    messages = [HumanMessage(content="x" * 20_000), AIMessage(content="ok")]
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])

    summary, recent = await condense_history(
        messages,
        keep_recent_turns=10,
        recent_history_token_budget=100,
        existing_summary=None,
        gateway=gateway,
    )

    assert summary == "condensed"
    assert recent == [messages[-1]]  # the huge message was folded away
    assert len(gateway.calls) == 1


async def test_token_budget_never_folds_away_the_single_most_recent_message():
    # Even a message that alone blows the budget stays verbatim — nothing to
    # fold it against without losing it entirely.
    messages = [HumanMessage(content="x" * 20_000)]
    result = await condense_history(
        messages, keep_recent_turns=10, recent_history_token_budget=1, gateway=RaisingGateway()
    )
    assert result == (None, messages)


async def test_chat_reply_only_condenses_the_unfolded_tail_on_later_turns():
    # First turn: 16 messages, past keep_recent_turns=10 -> one fold.
    long_history = _turns(8)
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=long_history)
    context = TutorContext()
    gateway = ScriptedGateway(
        [SummaryOutput(summary="rolled up"), AIMessage(content="first reply")]
    )
    flow = TutorFlow(state, context, gateway=gateway)
    await flow.chat_reply()

    assert state.chat_summary == "rolled up"
    assert state.condensed_message_count == len(long_history) - 10

    # Second turn: one more exchange appended. Only the newly unfolded
    # messages should be sent to the summary module, not the whole history
    # (which already includes turns folded on the prior call).
    state.messages = state.messages + _turns(1)
    gateway.replies = [SummaryOutput(summary="rolled up again"), AIMessage(content="second reply")]
    gateway.calls.clear()
    await flow.chat_reply()

    summary_call_messages = gateway.calls[0]["messages"]
    transcript = summary_call_messages[-1].content
    assert "question 0" not in transcript  # already folded on the first call
    assert "rolled up" in transcript  # prior summary carried forward
    assert state.condensed_message_count == len(state.messages) - 10


async def test_chat_reply_leaves_summary_none_for_short_threads():
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content="hi")])
    context = TutorContext()
    gateway = ScriptedGateway([AIMessage(content="hello!")])
    flow = TutorFlow(state, context, gateway=gateway)

    await flow.chat_reply()

    assert state.chat_summary is None
    assert len(gateway.calls) == 1  # no summary module call happened
