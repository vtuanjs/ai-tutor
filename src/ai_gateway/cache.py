"""Caching layer for gateway calls — STRUCTURE ONLY, not implemented yet.

Planned (ai.md §7: prompt caching / semantic caching):
- Exact cache: key = hash(messages, model_chain, temperature, schema/tools
  fingerprint) -> stored AIMessage. Cheap, safe, good for repeated identical
  calls (e.g. the same worked-solution question).
- Semantic cache: embed the query, serve a stored answer when similarity
  exceeds a threshold. Only for tolerant surfaces (chat), never for
  structured/graded outputs; needs an invalidation story (model/prompt
  version in the key) before it ships.

Integration point: `AIGateway` will accept a `ChatCache` and consult it at
the top of `chat()` (before the fallback loop) and populate it on success.
`NullCache` is the default so wiring the parameter in is behavior-neutral.
"""

from typing import Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage


class ChatCache(Protocol):
    """Contract every cache backend must satisfy."""

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
    ) -> AIMessage | None:
        """Return a cached reply, or None on miss."""
        ...

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage,
        *,
        model_chain: Sequence[str],
        temperature: float,
    ) -> None: ...


class NullCache:
    """No-op cache: always misses. The default until a real backend lands."""

    async def get(self, messages, *, model_chain, temperature) -> AIMessage | None:
        return None

    async def set(self, messages, reply, *, model_chain, temperature) -> None:
        return None


class SemanticCache:
    """Embedding-similarity cache. Not implemented yet — currently behaves
    like `NullCache` (always misses, stores nothing) so it can be wired in
    today without changing behavior. Planned backend: vector store +
    similarity threshold + model/prompt-versioned keys."""

    def __init__(self, similarity_threshold: float = 0.95):
        self.similarity_threshold = similarity_threshold

    async def get(self, messages, *, model_chain, temperature) -> AIMessage | None:
        # TODO(semantic-cache): embed query, look up nearest stored entry,
        # return its reply when similarity >= threshold.
        return None

    async def set(self, messages, reply, *, model_chain, temperature) -> None:
        # TODO(semantic-cache): embed and persist (query, reply, versions).
        return None
