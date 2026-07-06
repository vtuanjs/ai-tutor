"""Builds LangChain chat model clients for a "<provider>:<model>" id.

Isolates provider-SDK wiring — which settings field holds a provider's API
key, provider-specific `base_url` quirks, extended-thinking kwargs — so
`AIGateway` only ever deals with already-configured `BaseChatModel`
instances, never provider kwargs directly.
"""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from ai_gateway.providers import Provider
from ai_gateway.settings import OLLAMA_CLOUD_BASE_URL, Settings
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS, thinking_kwargs
from pkg.utils import parse_model_id

PROVIDER_KEY_FIELDS = {
    Provider.OPENAI: "openai_api_key",
    Provider.OPENROUTER: "openrouter_api_key",
    Provider.ANTHROPIC: "anthropic_api_key",
    Provider.GOOGLE_GENAI: "google_api_key",
    Provider.ALIBABA: "alibaba_api_key",
    Provider.ANYAPI: "anyapi_api_key",
    Provider.GROQ: "groq_api_key",
    Provider.OLLAMA: "ollama_api_key",
    Provider.GITHUB: "github_model_key",
    Provider.HYPERBOLIC: "hyperbolic_api_key",
}


def parse_provider(provider: str) -> Provider | None:
    """`Provider(provider)`, or None for a provider not in the enum (assume
    the SDK picks up credentials/behavior from env, same as an unrecognized
    `Model` is assumed tool-capable elsewhere)."""
    try:
        return Provider(provider)
    except ValueError:
        return None


def has_credentials(settings: Settings, provider: str) -> bool:
    provider_enum = parse_provider(provider)
    if provider_enum is None:
        return True
    if provider_enum == Provider.OLLAMA:
        # Ollama Cloud needs OLLAMA_API_KEY; pointed anywhere else (a
        # self-hosted/local server) needs no auth at all.
        return bool(settings.ollama_api_key) or settings.ollama_base_url != OLLAMA_CLOUD_BASE_URL
    key_field = PROVIDER_KEY_FIELDS.get(provider_enum)
    if key_field is None:
        return True
    return bool(getattr(settings, key_field))


def ollama_connection_kwargs_for(base_url: str, api_key: str) -> dict[str, Any]:
    """`base_url`/auth kwargs for any `langchain-ollama` client (`ChatOllama`
    or `OllamaEmbeddings`) — the underlying `ollama` SDK takes no `api_key`
    constructor kwarg; auth is a bearer token header instead, passed through
    `client_kwargs` to its httpx client."""
    kwargs: dict[str, Any] = {}
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["client_kwargs"] = {"headers": {"Authorization": f"Bearer {api_key}"}}
    return kwargs


def ollama_connection_kwargs(settings: Settings) -> dict[str, Any]:
    """`Provider.OLLAMA` (chat)'s connection — see
    `ollama_connection_kwargs_for`. `ai_gateway.embeddings.build_embeddings_model`
    uses its own `Provider.OLLAMA_EMBED` settings
    (`ollama_embed_base_url`/`ollama_embed_api_key`) instead, since the
    embedding model is deliberately routed independently of chat (e.g. a
    local Ollama server for embeddings while chat stays cloud-first)."""
    return ollama_connection_kwargs_for(settings.ollama_base_url, settings.ollama_api_key)


def build_chat_model(
    settings: Settings,
    model_id: str,
    temperature: float,
    *,
    thinking: bool = False,
    thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
    max_tokens: int | None = None,
) -> BaseChatModel:
    provider, model = parse_model_id(model_id)
    provider_enum = parse_provider(provider)
    kwargs: dict[str, Any] = {"model_provider": provider, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    key_field = PROVIDER_KEY_FIELDS.get(provider_enum) if provider_enum else None
    if key_field and getattr(settings, key_field) and provider_enum != Provider.OLLAMA:
        kwargs["api_key"] = getattr(settings, key_field)
    if provider_enum == Provider.OLLAMA:
        kwargs.update(ollama_connection_kwargs(settings))
    if provider_enum == Provider.OPENAI and settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    if provider_enum == Provider.OPENROUTER:
        # OpenRouter speaks the OpenAI wire format too — ride "openai" with
        # its own base_url/key, same pattern as Alibaba/AnyAPI/Groq.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.openrouter_base_url
    if provider_enum == Provider.ALIBABA:
        # DashScope speaks the OpenAI wire format — no native LangChain
        # integration, so ride "openai" with Alibaba's own base_url/key.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.alibaba_base_url
    if provider_enum == Provider.ANYAPI:
        # AnyAPI (https://anyapi.ai) speaks the OpenAI wire format too — ride
        # "openai" with its own base_url/key, same pattern as Alibaba.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.anyapi_base_url
    if provider_enum == Provider.GROQ:
        # Groq (https://console.groq.com) speaks the OpenAI wire format too —
        # ride "openai" with its own base_url/key, same pattern as Alibaba.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.groq_base_url
    if provider_enum == Provider.GITHUB:
        # GitHub Models (https://github.com/marketplace/models) speaks the
        # OpenAI wire format too — ride "openai" with its own base_url/key,
        # same pattern as Alibaba/AnyAPI/Groq.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.github_base_url
    if provider_enum == Provider.HYPERBOLIC:
        # Hyperbolic (https://hyperbolic.ai) speaks the OpenAI wire format
        # too — ride "openai" with its own base_url/key, same pattern as
        # Alibaba/AnyAPI/Groq/GitHub.
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = settings.hyperbolic_base_url
    if thinking:
        kwargs.update(thinking_kwargs(provider_enum, thinking_budget_tokens))
    return init_chat_model(model, **kwargs)


def structured_output_method(provider_enum: Provider | None) -> str | None:
    """Per-provider override for `with_structured_output`'s `method` kwarg.

    `None` leaves each integration's own default in place (e.g. `langchain-ollama`
    defaults to `"json_schema"`, which binds Ollama's `format=<json schema>` param
    for constrained decoding). Ollama Cloud's larger cloud-hosted models (e.g.
    `gpt-oss:*-cloud`) don't reliably honor that constraint — they return
    free-form prose that fails `JsonOutputParser`. `"function_calling"` routes
    through tool-calling instead, which these models follow far more reliably.
    Groq rides `langchain-openai`, whose default `"json_schema"` method sends
    `response_format={"type": "json_schema", ...}` — not every model in Groq's
    catalog (e.g. `llama-3.1-8b-instant`) supports that response format, and the
    request is rejected outright (400) rather than degrading gracefully.
    `"function_calling"` is broadly supported across Groq's catalog instead.
    """
    if provider_enum in (Provider.OLLAMA, Provider.GROQ):
        return "function_calling"
    return None
