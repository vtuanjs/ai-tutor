import pytest
from langchain_core.messages import AIMessage

from ai_tutor.gateway import AIGateway, AllProvidersFailedError, GatewayError
from ai_tutor.settings import Settings


class RateLimitError(Exception):
    """Name-matched as transient by the gateway."""


class FakeClient:
    """Stands in for a LangChain chat model; scripted to fail N times."""

    def __init__(self, reply: str = "ok", failures: int = 0, exc: Exception | None = None):
        self.reply = reply
        self.failures = failures
        self.exc = exc or RateLimitError("429")
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return AIMessage(content=self.reply)

    def with_structured_output(self, schema):
        return self


def make_gateway(clients: dict[str, FakeClient], **settings_overrides) -> AIGateway:
    settings_kwargs = {
        "openai_api_key": "sk-test",
        "anthropic_api_key": "sk-ant-test",
        "google_api_key": "",
        "llm_retry_base_seconds": 0.0,
        "circuit_failure_threshold": 2,
        **settings_overrides,
    }
    settings = Settings(_env_file=None, **settings_kwargs)
    gateway = AIGateway(settings)
    gateway._client = lambda model_id, temperature: clients[model_id]  # type: ignore[method-assign]
    return gateway


async def test_primary_model_succeeds():
    clients = {"openai:gpt-4o-mini": FakeClient(reply="hello")}
    gateway = make_gateway(clients)
    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "hello"


async def test_falls_back_to_next_provider_on_failure():
    clients = {
        "openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("permanent")),
        "anthropic:claude-haiku-4-5": FakeClient(reply="fallback"),
    }
    gateway = make_gateway(clients)
    result = await gateway.chat(
        "hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"]
    )
    assert result.content == "fallback"


async def test_transient_error_retried_on_same_model():
    clients = {"openai:gpt-4o-mini": FakeClient(reply="recovered", failures=2)}
    gateway = make_gateway(clients, llm_max_retries=2)
    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "recovered"
    assert clients["openai:gpt-4o-mini"].calls == 3


async def test_all_failed_raises_with_attempt_details():
    clients = {
        "openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("boom")),
        "anthropic:claude-haiku-4-5": FakeClient(failures=99, exc=ValueError("bang")),
    }
    gateway = make_gateway(clients, llm_max_retries=0)
    with pytest.raises(AllProvidersFailedError) as excinfo:
        await gateway.chat("hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"])
    assert set(excinfo.value.attempts) == {"openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"}


async def test_circuit_opens_and_skips_provider():
    failing = FakeClient(failures=99, exc=ValueError("down"))
    healthy = FakeClient(reply="via-anthropic")
    clients = {"openai:gpt-4o-mini": failing, "anthropic:claude-haiku-4-5": healthy}
    gateway = make_gateway(clients, llm_max_retries=0)
    chain = ["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"]

    # Two failures trip the openai circuit (threshold=2).
    await gateway.chat("hi", model_chain=chain)
    await gateway.chat("hi", model_chain=chain)
    assert gateway.breaker_states()["openai"] == "open"

    calls_before = failing.calls
    result = await gateway.chat("hi", model_chain=chain)
    assert result.content == "via-anthropic"
    assert failing.calls == calls_before  # openai skipped without a network call


async def test_models_without_credentials_are_skipped():
    clients = {"anthropic:claude-haiku-4-5": FakeClient(reply="anthropic-only")}
    gateway = make_gateway(clients, openai_api_key="")
    result = await gateway.chat(
        "hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"]
    )
    assert result.content == "anthropic-only"


async def test_no_credentials_at_all_raises():
    gateway = make_gateway({}, openai_api_key="", anthropic_api_key="")
    with pytest.raises(GatewayError, match="credentials"):
        await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
