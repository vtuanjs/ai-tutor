"""Tests for the gateway's cache and tracer hooks (stub layers, wired in)."""

from langchain_core.messages import AIMessage

from ai_gateway.cache import NullCache, SemanticCache
from ai_gateway.tracing import NullTracer

from tests.test_gateway import FakeClient, make_gateway


class RecordingCache:
    def __init__(self, hit: AIMessage | None = None):
        self.hit = hit
        self.get_calls = 0
        self.set_calls = []

    async def get(self, messages, *, model_chain, temperature):
        self.get_calls += 1
        return self.hit

    async def set(self, messages, reply, *, model_chain, temperature):
        self.set_calls.append(reply)


class RecordingTracer:
    def __init__(self):
        self.events = []

    def on_call_start(self, model_chain):
        self.events.append(("start", list(model_chain)))

    def on_attempt(self, event):
        self.events.append((event.outcome, event.model_id))

    def on_call_end(self, *, succeeded, attempts):
        self.events.append(("end", succeeded, attempts))


async def test_cache_hit_skips_model_call():
    client = FakeClient(reply="fresh")
    gateway = make_gateway({"openai:gpt-4o-mini": client})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "cached"
    assert client.calls == 0


async def test_cache_populated_on_success():
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "fresh"
    assert cache.get_calls == 1
    assert [r.content for r in cache.set_calls] == ["fresh"]


async def test_tracer_records_failure_then_success():
    tracer = RecordingTracer()
    gateway = make_gateway(
        {
            "openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("permanent")),
            "anthropic:claude-haiku-4-5": FakeClient(reply="fallback"),
        }
    )
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"])
    outcomes = [e[0] for e in tracer.events]
    assert outcomes == ["start", "failure", "success", "end"]
    assert tracer.events[-1] == ("end", True, 2)


async def test_default_stubs_are_behavior_neutral():
    # NullCache and SemanticCache both always miss; NullTracer is a no-op —
    # a gateway wired with them behaves identically to one without.
    for cache in (NullCache(), SemanticCache()):
        gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
        gateway._cache = cache
        gateway._tracer = NullTracer()
        result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
        assert result.content == "ok"
