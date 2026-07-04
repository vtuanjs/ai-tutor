"""AI Gateway: single entry point for every LLM call in the system.

Responsibilities:
- Multi-provider support via LangChain's `init_chat_model` — model IDs are
  "<provider>:<model>" strings (e.g. "openai:gpt-4o-mini"), so adding a
  provider is a dependency + API key, not a code change.
- Fallback chains: callers pass (or inherit) an ordered list of models; the
  gateway tries each until one succeeds.
- Per-provider circuit breaker: a provider that keeps failing is skipped
  (fail fast) until its recovery window elapses.
- Bounded retry with exponential backoff for transient errors (rate limits,
  timeouts, 5xx) within a single model attempt.
"""

import asyncio
import logging
import time
from functools import lru_cache
from typing import Any, AsyncIterator, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from pydantic import BaseModel

from ai_gateway.cache import ChatCache, NullCache
from ai_gateway.circuit_breaker import CircuitBreaker, CircuitOpenError
from ai_gateway.errors import AllProvidersFailedError, GatewayError
from ai_gateway.tracing import CallEvent, GatewayTracer, LoggingTracer, NullTracer
from ai_gateway.models import TOOL_INCAPABLE_MODELS, VISION_CAPABLE_MODELS, Model
from ai_gateway.pricing import estimate_cost_usd
from ai_gateway.providers import Provider
from ai_gateway.settings import Settings, get_settings
from pkg.utils import exponential_backoff_delay, is_transient, parse_model_id

logger = logging.getLogger(__name__)

_PROVIDER_KEY_FIELDS = {
    Provider.OPENAI: "openai_api_key",
    Provider.ANTHROPIC: "anthropic_api_key",
    Provider.GOOGLE_GENAI: "google_api_key",
    Provider.ALIBABA: "alibaba_api_key",
}

DEFAULT_THINKING_BUDGET_TOKENS = 2048


def _messages_have_image(messages: Sequence[BaseMessage] | str) -> bool:
    """True if any message's content is a multimodal block list containing
    an image part — the same implicit-trigger style as `tools=` already
    uses to narrow the chain, so callers don't need a separate flag."""
    if isinstance(messages, str):
        return False
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("image_url", "image"):
                return True
    return False


def _usage_from_result(result: Any) -> tuple[int | None, int | None]:
    """(input_tokens, output_tokens) from an AIMessage's `usage_metadata`, or
    (None, None) for schema/tool results (a BaseModel, not an AIMessage) or
    providers that don't report usage."""
    usage = getattr(result, "usage_metadata", None)
    if not usage:
        return None, None
    return usage.get("input_tokens"), usage.get("output_tokens")


def _thinking_kwargs(provider_enum: Provider | None, budget_tokens: int) -> dict[str, Any]:
    """Provider-specific extra kwargs to enable extended/deliberate reasoning.

    Param names match each provider's documented extended-thinking API; if a
    provider's SDK version changes its shape, update here only — call sites
    stay on the generic `thinking=` toggle. Providers with no known
    extended-thinking mode (OpenAI's gpt-4o family, Ollama) get no extra
    kwargs — `thinking=True` is then a silent no-op for that model, same as
    an unrecognized `model_chain` entry falls through untouched elsewhere.
    """
    if provider_enum == Provider.ANTHROPIC:
        # The Anthropic API rejects any temperature other than 1 while
        # thinking is enabled, so this overrides whatever was requested.
        return {
            "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
            "temperature": 1,
        }
    if provider_enum == Provider.GOOGLE_GENAI:
        return {"thinking_budget": budget_tokens}
    return {}


def _apply_prompt_caching(
    messages: Sequence[BaseMessage] | str, provider_enum: Provider | None
) -> Sequence[BaseMessage] | str:
    """Mark the static system-prompt prefix cacheable for providers with
    explicit prompt caching (Anthropic today; a silent no-op elsewhere).

    Every caller builds messages with the system prompt first and dynamic
    content (history, the newest user turn) after — see
    `.claude/rules/architecture.md`'s flow/module layering — so the first
    `SystemMessage` is the one block guaranteed byte-identical across repeat
    calls, and the only one this marks. Returns a new list; never mutates
    the caller's messages, since the same object is reused across fallback
    attempts to other providers.
    """
    if provider_enum != Provider.ANTHROPIC or isinstance(messages, str):
        return messages
    result = list(messages)
    for i, message in enumerate(result):
        if not isinstance(message, SystemMessage):
            continue
        content = message.content
        if isinstance(content, str):
            blocks: list[Any] = [{"type": "text", "text": content}]
        else:
            blocks = [dict(block) if isinstance(block, dict) else block for block in content]
        if blocks and isinstance(blocks[-1], dict):
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
        result[i] = SystemMessage(content=blocks)
        break
    return result


class AIGateway:
    def __init__(
        self,
        settings: Settings | None = None,
        cache: ChatCache | None = None,
        tracer: GatewayTracer | None = None,
    ):
        self._settings = settings or get_settings()
        self._breakers: dict[str, CircuitBreaker] = {}
        self._clients: dict[tuple[str, float], BaseChatModel] = {}
        # Both default to no-ops; swap in real backends without touching call sites.
        self._cache = cache or NullCache()
        self._tracer = tracer or NullTracer()

    # -- public API ----------------------------------------------------------

    async def chat(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str] | None = None,
        temperature: float = 0.0,
        schema: type[BaseModel] | None = None,
        tools: Sequence[Any] | None = None,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
        **invoke_kwargs: Any,
    ) -> AIMessage | BaseModel:
        """Run a completion, falling back across the model chain.

        With `schema`, output is parsed into that Pydantic model via the
        provider's structured-output support. With `tools`, the chain is
        first narrowed to models that support tool-calling, and each client
        is bound to those tools before invocation. With `thinking=True`, each
        model that has a known extended-thinking mode (currently Anthropic,
        Google) runs it with a budget of `thinking_budget_tokens`; models
        with no such mode ignore the flag. Not wired into any task/tier yet —
        pass it explicitly per call until routing policy is decided.
        """
        candidates = self._candidate_models(
            model_chain,
            require_tools=bool(tools),
            require_vision=_messages_have_image(messages),
        )
        logger.debug("chat(): candidate models=%s", candidates)
        # Only plain text completions with no extended reasoning are
        # cacheable — schema/tool/thinking calls carry state the cache key
        # doesn't cover.
        cacheable = schema is None and not tools and not thinking
        if cacheable:
            cached = await self._cache.get(
                messages, model_chain=candidates, temperature=temperature
            )
            if cached is not None:
                return cached

        self._tracer.on_call_start(candidates)
        attempts: dict[str, str] = {}
        for model_id in candidates:
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(provider)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                self._tracer.on_attempt(
                    CallEvent(model_id, provider, "skipped_circuit_open", error=str(exc))
                )
                continue

            start = time.monotonic()
            try:
                result = await self._invoke_with_retry(
                    model_id,
                    messages,
                    temperature,
                    schema,
                    tools,
                    invoke_kwargs,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                )
            except Exception as exc:  # noqa: BLE001 — classified below
                await breaker.record_failure()
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                self._tracer.on_attempt(
                    CallEvent(
                        model_id,
                        provider,
                        "failure",
                        latency_ms=(time.monotonic() - start) * 1000,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                logger.warning("Model %s failed, trying next in chain: %s", model_id, exc)
                continue

            await breaker.record_success()
            logger.info("AI call succeeded: model=%s", model_id)
            input_tokens, output_tokens = _usage_from_result(result)
            self._tracer.on_attempt(
                CallEvent(
                    model_id,
                    provider,
                    "success",
                    latency_ms=(time.monotonic() - start) * 1000,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=estimate_cost_usd(model_id, input_tokens, output_tokens),
                )
            )
            self._tracer.on_call_end(succeeded=True, attempts=len(attempts) + 1)
            if cacheable and isinstance(result, AIMessage):
                await self._cache.set(
                    messages, result, model_chain=candidates, temperature=temperature
                )
            return result

        self._tracer.on_call_end(succeeded=False, attempts=len(attempts))
        raise AllProvidersFailedError(attempts)

    async def stream(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str] | None = None,
        temperature: float = 0.0,
        **invoke_kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream text chunks. Falls back to the next model only if the
        current one fails before emitting its first token — after that, a
        mid-stream error propagates (the client already saw partial output).

        Unlike `chat()`, a streamed call has a meaningful gap between first
        and last token, so the emitted `CallEvent` carries both `ttft_ms`
        (time to first token) and `latency_ms` (time to last token / total
        call time) — no token/cost fields, since provider `astream` chunks
        don't reliably carry `usage_metadata` across providers.
        """
        candidates = self._candidate_models(model_chain, require_tools=False)
        logger.debug("stream(): candidate models=%s", candidates)
        self._tracer.on_call_start(candidates)
        attempts: dict[str, str] = {}
        for model_id in candidates:
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(provider)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                self._tracer.on_attempt(
                    CallEvent(model_id, provider, "skipped_circuit_open", error=str(exc))
                )
                continue

            client = self._client(model_id, temperature)
            try:
                provider_enum: Provider | None = Provider(provider)
            except ValueError:
                provider_enum = None
            cached_messages = _apply_prompt_caching(messages, provider_enum)
            start = time.monotonic()
            ttft_ms: float | None = None
            emitted = False
            try:
                async for chunk in client.astream(cached_messages, **invoke_kwargs):
                    text = chunk.text() if callable(getattr(chunk, "text", None)) else chunk.text
                    if text:
                        if not emitted:
                            ttft_ms = (time.monotonic() - start) * 1000
                        emitted = True
                        yield text
            except Exception as exc:  # noqa: BLE001
                await breaker.record_failure()
                self._tracer.on_attempt(
                    CallEvent(
                        model_id,
                        provider,
                        "failure",
                        latency_ms=(time.monotonic() - start) * 1000,
                        ttft_ms=ttft_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                if emitted:
                    self._tracer.on_call_end(succeeded=False, attempts=len(attempts) + 1)
                    raise
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Stream from %s failed pre-token, falling back: %s", model_id, exc)
                continue

            await breaker.record_success()
            logger.info("AI stream succeeded: model=%s", model_id)
            self._tracer.on_attempt(
                CallEvent(
                    model_id,
                    provider,
                    "success",
                    latency_ms=(time.monotonic() - start) * 1000,
                    ttft_ms=ttft_ms,
                )
            )
            self._tracer.on_call_end(succeeded=True, attempts=len(attempts) + 1)
            return

        self._tracer.on_call_end(succeeded=False, attempts=len(attempts))
        raise AllProvidersFailedError(attempts)

    def breaker_states(self) -> dict[str, str]:
        """Provider -> circuit state, for health/observability endpoints."""
        return {name: breaker.state.value for name, breaker in self._breakers.items()}

    # -- internals -----------------------------------------------------------

    def _candidate_models(
        self,
        model_chain: Sequence[str] | None,
        *,
        require_tools: bool = False,
        require_vision: bool = False,
    ) -> list[str]:
        chain = list(model_chain or self._settings.default_model_chain)
        available = [m for m in chain if self._has_credentials(parse_model_id(m)[0])]
        if not available:
            raise GatewayError(f"No model in chain {chain} has credentials configured; check .env")
        if require_tools:
            available = [m for m in available if self._supports_tools(m)]
            if not available:
                raise GatewayError(f"No model in chain {chain} supports tool-calling")
        if require_vision:
            available = [m for m in available if self._supports_vision(m)]
            if not available:
                raise GatewayError(f"No model in chain {chain} supports image input")
        return available

    def _supports_tools(self, model_id: str) -> bool:
        _, model = parse_model_id(model_id)
        try:
            model_enum = Model(model)
        except ValueError:
            # Unrecognized model: assume tool-capable, let the call fail naturally if not.
            return True
        return model_enum not in TOOL_INCAPABLE_MODELS

    def _supports_vision(self, model_id: str) -> bool:
        _, model = parse_model_id(model_id)
        try:
            model_enum = Model(model)
        except ValueError:
            # Unrecognized model: assume vision-incapable — unlike tool-calling,
            # most configured models can't see images, so this is an allowlist.
            return False
        return model_enum in VISION_CAPABLE_MODELS

    def _has_credentials(self, provider: str) -> bool:
        try:
            key_field = _PROVIDER_KEY_FIELDS.get(Provider(provider))
        except ValueError:
            # Unrecognized provider: assume the SDK picks up credentials from env.
            return True
        if key_field is None:
            return True
        return bool(getattr(self._settings, key_field))

    def _breaker(self, provider: str) -> CircuitBreaker:
        if provider not in self._breakers:
            self._breakers[provider] = CircuitBreaker(
                name=provider,
                failure_threshold=self._settings.circuit_failure_threshold,
                recovery_seconds=self._settings.circuit_recovery_seconds,
                half_open_max_calls=self._settings.circuit_half_open_max_calls,
            )
        return self._breakers[provider]

    def _client(
        self,
        model_id: str,
        temperature: float,
        *,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
    ) -> BaseChatModel:
        cache_key = (model_id, temperature, thinking, thinking_budget_tokens)
        if cache_key not in self._clients:
            provider, model = parse_model_id(model_id)
            kwargs: dict[str, Any] = {"model_provider": provider, "temperature": temperature}
            try:
                provider_enum: Provider | None = Provider(provider)
            except ValueError:
                provider_enum = None
            key_field = _PROVIDER_KEY_FIELDS.get(provider_enum) if provider_enum else None
            if key_field and getattr(self._settings, key_field):
                kwargs["api_key"] = getattr(self._settings, key_field)
            if provider_enum == Provider.OLLAMA:
                kwargs["base_url"] = self._settings.ollama_base_url
            if provider_enum == Provider.OPENAI and self._settings.openai_base_url:
                kwargs["base_url"] = self._settings.openai_base_url
            if provider_enum == Provider.ALIBABA:
                # DashScope speaks the OpenAI wire format — no native LangChain
                # integration, so ride "openai" with Alibaba's own base_url/key.
                kwargs["model_provider"] = "openai"
                kwargs["base_url"] = self._settings.alibaba_base_url
            if thinking:
                kwargs.update(_thinking_kwargs(provider_enum, thinking_budget_tokens))
            self._clients[cache_key] = init_chat_model(model, **kwargs)
        return self._clients[cache_key]

    async def _invoke_with_retry(
        self,
        model_id: str,
        messages: Sequence[BaseMessage] | str,
        temperature: float,
        schema: type[BaseModel] | None,
        tools: Sequence[Any] | None,
        invoke_kwargs: dict[str, Any],
        *,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
    ) -> AIMessage | BaseModel:
        client: Any = self._client(
            model_id, temperature, thinking=thinking, thinking_budget_tokens=thinking_budget_tokens
        )
        if tools:
            client = client.bind_tools(tools)
        if schema is not None:
            client = client.with_structured_output(schema)

        provider, _ = parse_model_id(model_id)
        try:
            provider_enum: Provider | None = Provider(provider)
        except ValueError:
            provider_enum = None
        cached_messages = _apply_prompt_caching(messages, provider_enum)

        last_exc: Exception | None = None
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                return await client.ainvoke(cached_messages, **invoke_kwargs)
            except Exception as exc:  # noqa: BLE001 — classified below
                last_exc = exc
                if not is_transient(exc) or attempt == self._settings.llm_max_retries:
                    raise
                delay = exponential_backoff_delay(self._settings.llm_retry_base_seconds, attempt)
                logger.info(
                    "Transient error from %s (attempt %d), retrying in %.1fs: %s",
                    model_id,
                    attempt + 1,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)
        raise last_exc  # pragma: no cover — unreachable, loop always returns/raises


@lru_cache
def get_gateway() -> AIGateway:
    # The app-wide singleton gets the real logging exporter; `AIGateway()`
    # constructed directly (tests, ad hoc scripts) still defaults to
    # `NullTracer` so nothing outside the app's own gateway logs anything.
    return AIGateway(tracer=LoggingTracer())
