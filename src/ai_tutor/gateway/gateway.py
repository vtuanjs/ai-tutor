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
from functools import lru_cache
from typing import Any, AsyncIterator, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from ai_tutor.gateway.circuit_breaker import CircuitBreaker, CircuitOpenError
from ai_tutor.gateway.errors import AllProvidersFailedError, GatewayError
from ai_tutor.settings import Settings, get_settings
from pkg.utils import exponential_backoff_delay, is_transient, parse_model_id

logger = logging.getLogger(__name__)

_PROVIDER_KEY_FIELDS = {
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "google_genai": "google_api_key",
}


class AIGateway:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._breakers: dict[str, CircuitBreaker] = {}
        self._clients: dict[tuple[str, float], BaseChatModel] = {}

    # -- public API ----------------------------------------------------------

    async def chat(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str] | None = None,
        temperature: float = 0.0,
        schema: type[BaseModel] | None = None,
        **invoke_kwargs: Any,
    ) -> AIMessage | BaseModel:
        """Run a completion, falling back across the model chain.

        With `schema`, output is parsed into that Pydantic model via the
        provider's structured-output support.
        """
        attempts: dict[str, str] = {}
        for model_id in self._candidate_models(model_chain):
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(provider)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                continue

            try:
                result = await self._invoke_with_retry(
                    model_id, messages, temperature, schema, invoke_kwargs
                )
            except Exception as exc:  # noqa: BLE001 — classified below
                await breaker.record_failure()
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Model %s failed, trying next in chain: %s", model_id, exc)
                continue

            await breaker.record_success()
            return result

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
        """
        attempts: dict[str, str] = {}
        for model_id in self._candidate_models(model_chain):
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(provider)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                continue

            client = self._client(model_id, temperature)
            emitted = False
            try:
                async for chunk in client.astream(messages, **invoke_kwargs):
                    text = chunk.text() if callable(getattr(chunk, "text", None)) else chunk.text
                    if text:
                        emitted = True
                        yield text
            except Exception as exc:  # noqa: BLE001
                await breaker.record_failure()
                if emitted:
                    raise
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Stream from %s failed pre-token, falling back: %s", model_id, exc)
                continue

            await breaker.record_success()
            return

        raise AllProvidersFailedError(attempts)

    def breaker_states(self) -> dict[str, str]:
        """Provider -> circuit state, for health/observability endpoints."""
        return {name: breaker.state.value for name, breaker in self._breakers.items()}

    # -- internals -----------------------------------------------------------

    def _candidate_models(self, model_chain: Sequence[str] | None) -> list[str]:
        chain = list(model_chain or self._settings.default_model_chain)
        available = [m for m in chain if self._has_credentials(parse_model_id(m)[0])]
        if not available:
            raise GatewayError(
                f"No model in chain {chain} has credentials configured; check .env"
            )
        return available

    def _has_credentials(self, provider: str) -> bool:
        key_field = _PROVIDER_KEY_FIELDS.get(provider)
        if key_field is None:
            # Unknown provider: assume the SDK picks up credentials from env.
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

    def _client(self, model_id: str, temperature: float) -> BaseChatModel:
        cache_key = (model_id, temperature)
        if cache_key not in self._clients:
            provider, model = parse_model_id(model_id)
            kwargs: dict[str, Any] = {"model_provider": provider, "temperature": temperature}
            key_field = _PROVIDER_KEY_FIELDS.get(provider)
            if key_field and getattr(self._settings, key_field):
                kwargs["api_key"] = getattr(self._settings, key_field)
            if provider == "ollama":
                kwargs["base_url"] = self._settings.ollama_base_url
            self._clients[cache_key] = init_chat_model(model, **kwargs)
        return self._clients[cache_key]

    async def _invoke_with_retry(
        self,
        model_id: str,
        messages: Sequence[BaseMessage] | str,
        temperature: float,
        schema: type[BaseModel] | None,
        invoke_kwargs: dict[str, Any],
    ) -> AIMessage | BaseModel:
        client: Any = self._client(model_id, temperature)
        if schema is not None:
            client = client.with_structured_output(schema)

        last_exc: Exception | None = None
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                return await client.ainvoke(messages, **invoke_kwargs)
            except Exception as exc:  # noqa: BLE001 — classified below
                last_exc = exc
                if not is_transient(exc) or attempt == self._settings.llm_max_retries:
                    raise
                delay = exponential_backoff_delay(self._settings.llm_retry_base_seconds, attempt)
                logger.info(
                    "Transient error from %s (attempt %d), retrying in %.1fs: %s",
                    model_id, attempt + 1, delay, exc,
                )
                await asyncio.sleep(delay)
        raise last_exc  # pragma: no cover — unreachable, loop always returns/raises


@lru_cache
def get_gateway() -> AIGateway:
    return AIGateway()
