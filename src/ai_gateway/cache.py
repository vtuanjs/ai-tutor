"""Exact-match reply cache for gateway calls.

Key = hash(messages, model_chain, temperature, schema fingerprint) -> stored
reply. Cheap, safe, good for repeated identical calls (e.g. two students
submitting the same worked-solution question) — never for calls with
`tools` or `thinking`, whose behavior isn't fully captured by this key (see
`AIGateway.chat`'s `cacheable` check).

Semantic caching (embed the query, serve a stored answer above a similarity
threshold) is a different, riskier design — never safe for structured/graded
output, needs an invalidation story (model/prompt version in the key) — and
is left as a stub below until there's a concrete need for it.

Integration point: `AIGateway` accepts a `ChatCache` and consults it at the
top of `chat()` (before the fallback loop) and populates it on success.
`NullCache` is the default so wiring the parameter in is behavior-neutral.
"""

from typing import Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel


class ChatCache(Protocol):
    """Contract every cache backend must satisfy. `schema` is the module's
    output type for structured calls (`None` for plain-text calls) — part of
    the cache key, since the same messages/model/temperature could be
    requested under different output schemas."""

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> AIMessage | BaseModel | None:
        """Return a cached reply, or None on miss."""
        ...

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> None: ...


class NullCache:
    """No-op cache: always misses. The default when no cache backend
    (`storages.redis.RedisChatCacheStore` today) is configured."""

    async def get(self, messages, *, model_chain, temperature, schema=None):
        return None

    async def set(self, messages, reply, *, model_chain, temperature, schema=None) -> None:
        return None


class SemanticCache:
    """Embedding-similarity cache. Not implemented yet — currently behaves
    like `NullCache` (always misses, stores nothing) so it can be wired in
    today without changing behavior. Planned backend: vector store +
    similarity threshold + model/prompt-versioned keys."""

    def __init__(self, similarity_threshold: float = 0.95):
        self.similarity_threshold = similarity_threshold

    async def get(self, messages, *, model_chain, temperature, schema=None):
        # TODO(semantic-cache): embed query, look up nearest stored entry,
        # return its reply when similarity >= threshold.
        return None

    async def set(self, messages, reply, *, model_chain, temperature, schema=None) -> None:
        # TODO(semantic-cache): embed and persist (query, reply, versions).
        return None
