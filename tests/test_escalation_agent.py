"""Tests for EscalationAgent — gateway, embeddings, the embedding-cache
backend, and the escalation audit store all stubbed; no real model calls,
no real DB, no network."""

from contextlib import asynccontextmanager

import ai_gateway.cache as cache_module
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


class FakeEmbeddingCacheStore:
    """Stands in for `storages.postgres.PostgresEmbeddingCacheStore` — its
    own DB-facing behavior (schema-mismatch guard, error handling) is
    covered separately in `tests/test_postgres_embedding_cache_store.py`."""

    def __init__(self, hit: dict | None = None):
        self.hit = hit
        self.find_calls: list[dict] = []
        self.save_calls: list[dict] = []

    async def find_similar(self, *, namespace, embedding, threshold):
        self.find_calls.append({"namespace": namespace, "embedding": embedding})
        return self.hit

    async def save(self, *, namespace, embedding, payload, source_ref=None):
        self.save_calls.append(
            {
                "namespace": namespace,
                "embedding": embedding,
                "payload": payload,
                "source_ref": source_ref,
            }
        )


class _FakeEscalationRow:
    def __init__(self, id: str):
        self.id = id


class FakeEscalationStore:
    """Stands in for `storages.postgres.PostgresEscalationStore` — its own
    DB-facing behavior is covered separately in
    `tests/test_escalation_store.py`."""

    def __init__(self, next_id: str = "escalation-1"):
        self.next_id = next_id
        self.save_calls: list[dict] = []

    async def save(self, **kwargs):
        self.save_calls.append(kwargs)
        return _FakeEscalationRow(self.next_id)


def _patch_backend(monkeypatch, backend):
    monkeypatch.setattr(agent_module, "get_embedding_cache_store", lambda: backend)


def _patch_escalation_store(monkeypatch, store: FakeEscalationStore | None = None):
    store = store or FakeEscalationStore()

    @asynccontextmanager
    async def _get_escalation_store():
        yield store

    monkeypatch.setattr(agent_module, "get_escalation_store", _get_escalation_store)
    return store


def _patch_embed(monkeypatch, vector):
    async def _embed(text, model_chain=None):
        return vector

    # embed_text is called from ai_gateway.cache.SemanticCache, not
    # agent.py directly, since the semantic-reuse logic now lives there.
    monkeypatch.setattr(cache_module, "embed_text", _embed)


async def test_escalates_and_persists_when_no_similar_match(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0, 0.0])
    backend = FakeEmbeddingCacheStore(hit=None)
    _patch_backend(monkeypatch, backend)
    escalation_store = _patch_escalation_store(monkeypatch, FakeEscalationStore("escalation-42"))
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["do X", "do Y"], final_answer="42"))

    result = await EscalationAgent(gateway=gateway).run("integrate x^2 sin x")

    assert (
        result
        == f"Step 1: do X\n\nStep 2: do Y\n\nFinal answer: 42\n\n{agent_module.STABILITY_NOTE}"
    )
    assert len(gateway.calls) == 1
    assert gateway.calls[0]["thinking"] is True

    # Audit trail (tool_escalations) gets a row...
    assert len(escalation_store.save_calls) == 1
    assert escalation_store.save_calls[0]["question"] == "integrate x^2 sin x"
    assert escalation_store.save_calls[0]["reply_payload"] == {
        "steps": ["do X", "do Y"],
        "final_answer": "42",
    }

    # ...and the semantic cache (a separate table) is populated, linked back
    # to that audit row via source_ref. The namespace is sharded by the
    # numbers in the question so a different-operand paraphrase can never
    # hit this entry (see test_numeric_signature_shards_the_cache_namespace).
    assert len(backend.save_calls) == 1
    assert backend.save_calls[0]["namespace"] == "EscalationOutput:2"
    assert backend.save_calls[0]["payload"] == {"steps": ["do X", "do Y"], "final_answer": "42"}
    assert backend.save_calls[0]["embedding"] == [1.0, 0.0, 0.0]
    assert backend.save_calls[0]["source_ref"] == "escalation-42"


async def test_reuses_a_similar_prior_answer_without_calling_the_model(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0, 0.0])
    backend = FakeEmbeddingCacheStore(
        hit={"steps": ["cached step"], "final_answer": "cached answer"}
    )
    _patch_backend(monkeypatch, backend)
    escalation_store = _patch_escalation_store(monkeypatch)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["should not run"], final_answer="x"))

    result = await EscalationAgent(gateway=gateway).run("a similar question with 3 and 5")

    assert (
        result
        == f"Step 1: cached step\n\nFinal answer: cached answer\n\n{agent_module.STABILITY_NOTE}"
    )
    assert gateway.calls == []
    assert backend.save_calls == []
    # A cache hit doesn't generate a fresh audit event — no model call happened.
    assert escalation_store.save_calls == []
    assert backend.find_calls[0]["namespace"] == "EscalationOutput:3,5"


async def test_different_operands_never_hit_despite_a_near_identical_embedding(monkeypatch):
    # Regression test: cosine similarity alone was serving wrong answers for
    # near-paraphrases that differ only in their numbers — "integrate x^2
    # sin x" vs "integrate x^3 sin x" embed almost identically. The fake
    # backend below simulates that: it would return a hit no matter what
    # namespace it's asked for, so if the real bug were still present this
    # test would see the (wrong) cached answer served for the "x^3" question.
    _patch_embed(monkeypatch, [1.0, 0.0, 0.0])

    class NamespaceCheckingBackend(FakeEmbeddingCacheStore):
        async def find_similar(self, *, namespace, embedding, threshold):
            self.find_calls.append({"namespace": namespace, "embedding": embedding})
            return (
                {"steps": ["cached for x^2"], "final_answer": "wrong for x^3"}
                if (namespace == "EscalationOutput:2")
                else None
            )

    backend = NamespaceCheckingBackend()
    _patch_backend(monkeypatch, backend)
    _patch_escalation_store(monkeypatch)
    gateway = ScriptedModuleGateway(
        EscalationOutput(steps=["correct for x^3"], final_answer="correct answer")
    )

    result = await EscalationAgent(gateway=gateway).run("integrate x^3 sin x")

    assert backend.find_calls[0]["namespace"] == "EscalationOutput:3"
    assert "correct for x^3" in result
    assert "correct answer" in result
    assert len(gateway.calls) == 1


async def test_degrades_gracefully_when_no_embedding_available(monkeypatch):
    _patch_embed(monkeypatch, None)
    backend = FakeEmbeddingCacheStore()
    _patch_backend(monkeypatch, backend)
    _patch_escalation_store(monkeypatch)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="7"))

    result = await EscalationAgent(gateway=gateway).run("no embedding available")

    assert result == f"Step 1: step\n\nFinal answer: 7\n\n{agent_module.STABILITY_NOTE}"
    assert len(gateway.calls) == 1
    assert backend.save_calls == []


async def test_audit_persistence_failure_does_not_block_the_reply(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeEmbeddingCacheStore()
    _patch_backend(monkeypatch, backend)

    @asynccontextmanager
    async def _broken_escalation_store():
        raise RuntimeError("db down")
        yield  # pragma: no cover — unreachable, satisfies asynccontextmanager

    monkeypatch.setattr(agent_module, "get_escalation_store", _broken_escalation_store)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="7"))

    result = await EscalationAgent(gateway=gateway).run("q")

    assert result == f"Step 1: step\n\nFinal answer: 7\n\n{agent_module.STABILITY_NOTE}"
    # source_ref is None when the audit write failed — cache still gets populated.
    assert backend.save_calls[0]["source_ref"] is None


async def test_gateway_error_returns_error_string_not_raise(monkeypatch):
    _patch_embed(monkeypatch, None)
    gateway = ScriptedModuleGateway(GatewayError("no model available"))

    result = await EscalationAgent(gateway=gateway).run("hard question")

    assert result.startswith("Error:")
    assert "unavailable" in result


async def test_every_answer_carries_the_stability_note(monkeypatch):
    _patch_embed(monkeypatch, None)
    _patch_escalation_store(monkeypatch)
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="1"))
    result = await EscalationAgent(gateway=gateway).run("q")
    assert agent_module.STABILITY_NOTE in result


async def test_emits_escalating_then_thinking_status_when_escalating(monkeypatch):
    _patch_embed(monkeypatch, None)
    _patch_escalation_store(monkeypatch)
    emitted = []
    monkeypatch.setattr(
        agent_module, "emit_status", lambda status, **fields: emitted.append(status)
    )
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["step"], final_answer="1"))

    await EscalationAgent(gateway=gateway).run("q")

    assert emitted == [StatusStage.ESCALATING, StatusStage.THINKING]


async def test_no_status_emitted_on_a_cache_hit(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeEmbeddingCacheStore(hit={"steps": ["cached"], "final_answer": "x"})
    _patch_backend(monkeypatch, backend)
    emitted = []
    monkeypatch.setattr(
        agent_module, "emit_status", lambda status, **fields: emitted.append(status)
    )
    gateway = ScriptedModuleGateway(EscalationOutput(steps=["should not run"], final_answer="x"))

    await EscalationAgent(gateway=gateway).run("q")

    assert emitted == []
