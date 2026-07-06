"""Tests for ai_gateway.embeddings — no real provider/network, everything
stubbed by monkeypatching `build_embeddings_model`."""

import pytest

from ai_gateway import embeddings as embeddings_module
from ai_gateway.embeddings import build_embeddings_model, embed_text
from ai_gateway.providers import Provider
from ai_gateway.settings import Settings


class FakeEmbeddingsClient:
    def __init__(self, vector=None, exc: Exception | None = None):
        self.vector = vector or [0.1, 0.2, 0.3]
        self.exc = exc
        self.calls = 0

    async def aembed_query(self, text: str) -> list[float]:
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.vector


class TestBuildEmbeddingsModel:
    def test_unsupported_provider_raises(self):
        settings = Settings(_env_file=None)
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            build_embeddings_model(settings, "openai:text-embedding-3-small")

    def test_ollama_embed_provider_builds_a_client(self):
        settings = Settings(_env_file=None)
        client = build_embeddings_model(settings, "ollama_embed:nomic-embed-text")
        assert client.model == "nomic-embed-text"


async def test_embed_text_returns_vector_on_success(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0, 2.0, 3.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model_chain=["ollama_embed:nomic-embed-text"])
    assert result == [1.0, 2.0, 3.0]
    assert fake.calls == 1


async def test_embed_text_returns_none_when_every_model_fails(monkeypatch):
    fake = FakeEmbeddingsClient(exc=RuntimeError("boom"))
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model_chain=["ollama_embed:nomic-embed-text"])
    assert result is None


async def test_embed_text_falls_through_the_chain(monkeypatch):
    good = FakeEmbeddingsClient(vector=[9.0])
    bad = FakeEmbeddingsClient(exc=RuntimeError("boom"))
    clients = {"ollama_embed:bad-model": bad, "ollama_embed:nomic-embed-text": good}
    monkeypatch.setattr(
        embeddings_module, "build_embeddings_model", lambda settings, model_id: clients[model_id]
    )
    result = await embed_text(
        "hello", model_chain=["ollama_embed:bad-model", "ollama_embed:nomic-embed-text"]
    )
    assert result == [9.0]
    assert bad.calls == 1
    assert good.calls == 1


async def test_embed_text_uses_settings_default_chain_when_none_passed(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[5.0])
    seen_model_ids = []

    def _build(settings, model_id):
        seen_model_ids.append(model_id)
        return fake

    monkeypatch.setattr(embeddings_module, "build_embeddings_model", _build)
    result = await embed_text("hello")
    assert result == [5.0]
    assert seen_model_ids == [Provider.OLLAMA_EMBED.model_id("nomic-embed-text")]
