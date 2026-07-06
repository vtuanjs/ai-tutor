"""Tests for EscalationAgent — gateway, embeddings, and storage all
stubbed; no real model calls, no real DB, no network."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

from ai_gateway import GatewayError
from ai_tutor.modules.escalation import EscalationOutput
from ai_tutor.status import StatusStage
from ai_tutor.tools.escalation import agent as agent_module
from ai_tutor.tools.escalation.agent import EscalationAgent


class ScriptedModuleGateway:
    """Returns a scripted EscalationOutput (or raises), records each call."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class FakeEscalationStore:
    def __init__(self, hit=None):
        self.hit = hit
        self.saved: list[dict] = []

    async def find_similar(self, *, tool_group, embedding, threshold, limit=500):
        return self.hit

    async def save(self, **kwargs):
        self.saved.append(kwargs)
        return SimpleNamespace(**kwargs)


def _patch_store(monkeypatch, store):
    @asynccontextmanager
    async def _factory():
        yield store

    monkeypatch.setattr(agent_module, "get_escalation_store", _factory)


def _patch_embed(monkeypatch, vector):
    async def _embed(text):
        return vector

    monkeypatch.setattr(agent_module, "embed_text", _embed)


async def test_escalates_and_persists_when_no_similar_match(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0, 0.0])
    store = FakeEscalationStore(hit=None)
    _patch_store(monkeypatch, store)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["do X", "do Y"], final_answer="42"))

    result = await EscalationAgent(gateway=gateway).run("a hard question")

    assert (
        result
        == f"Step 1: do X\n\nStep 2: do Y\n\nFinal answer: 42\n\n{agent_module.STABILITY_NOTE}"
    )
    assert len(gateway.calls) == 1
    assert gateway.calls[0]["thinking"] is True
    assert len(store.saved) == 1
    assert store.saved[0]["question"] == "a hard question"
    assert store.saved[0]["steps"] == ["do X", "do Y"]
    assert store.saved[0]["final_answer"] == "42"
    assert store.saved[0]["embedding"] == [1.0, 0.0, 0.0]


async def test_reuses_a_similar_prior_answer_without_calling_the_model(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0, 0.0])
    hit = SimpleNamespace(steps=["cached step"], final_answer="cached answer")
    store = FakeEscalationStore(hit=hit)
    _patch_store(monkeypatch, store)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["should not run"], final_answer="x"))

    result = await EscalationAgent(gateway=gateway).run("a similar question")

    assert (
        result
        == f"Step 1: cached step\n\nFinal answer: cached answer\n\n{agent_module.STABILITY_NOTE}"
    )
    assert gateway.calls == []
    assert store.saved == []


async def test_degrades_gracefully_when_no_embedding_available(monkeypatch):
    _patch_embed(monkeypatch, None)
    store = FakeEscalationStore()
    _patch_store(monkeypatch, store)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="7"))

    result = await EscalationAgent(gateway=gateway).run("no embedding available")

    assert result == f"Step 1: step\n\nFinal answer: 7\n\n{agent_module.STABILITY_NOTE}"
    assert len(gateway.calls) == 1
    assert store.saved == []


async def test_gateway_error_returns_error_string_not_raise(monkeypatch):
    _patch_embed(monkeypatch, None)
    gateway = ScriptedModuleGateway(GatewayError("no model available"))

    result = await EscalationAgent(gateway=gateway).run("hard question")

    assert result.startswith("Error:")
    assert "unavailable" in result


async def test_every_answer_carries_the_stability_note(monkeypatch):
    _patch_embed(monkeypatch, None)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="1"))
    result = await EscalationAgent(gateway=gateway).run("q")
    assert agent_module.STABILITY_NOTE in result


async def test_emits_escalating_then_thinking_status_when_escalating(monkeypatch):
    _patch_embed(monkeypatch, None)
    emitted = []
    monkeypatch.setattr(
        agent_module, "emit_status", lambda status, **fields: emitted.append(status)
    )
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="1"))

    await EscalationAgent(gateway=gateway).run("q")

    assert emitted == [StatusStage.ESCALATING, StatusStage.THINKING]


async def test_no_status_emitted_on_a_cache_hit(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    hit = SimpleNamespace(steps=["cached"], final_answer="x")
    _patch_store(monkeypatch, FakeEscalationStore(hit=hit))
    emitted = []
    monkeypatch.setattr(
        agent_module, "emit_status", lambda status, **fields: emitted.append(status)
    )
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["should not run"], final_answer="x"))

    await EscalationAgent(gateway=gateway).run("q")

    assert emitted == []


async def test_reuse_lookup_failure_still_escalates(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])

    @asynccontextmanager
    async def _broken_factory():
        raise RuntimeError("db down")
        yield  # pragma: no cover — unreachable, satisfies generator shape

    monkeypatch.setattr(agent_module, "get_escalation_store", _broken_factory)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="9"))

    result = await EscalationAgent(gateway=gateway).run("question")

    assert result == f"Step 1: step\n\nFinal answer: 9\n\n{agent_module.STABILITY_NOTE}"
    assert len(gateway.calls) == 1
