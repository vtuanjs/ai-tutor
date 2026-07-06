"""Storage interfaces — the contract callers (e.g. `auth`) depend on instead
of a concrete database/ORM. Same shape as `ai_gateway.cache.ChatCache` /
`ai_gateway.tracing.GatewayTracer`: a `Protocol`, injected in rather than
imported concretely, so a caller (or a test) can swap the backend without
touching call sites. `storages.postgres` is the only implementation today.
"""

from datetime import datetime
from typing import Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from storages.postgres.models import (
    ChatThreadOwner,
    RefreshToken,
    ToolEscalation,
    UploadedFile,
    User,
)


class UserStore(Protocol):
    """Contract for user account persistence."""

    async def get_by_id(self, user_id: int) -> User | None: ...

    async def get_by_email(self, email: str) -> User | None: ...

    async def create(self, *, email: str, password: str) -> User: ...


class ChatThreadStore(Protocol):
    """Contract for chat-thread ownership persistence."""

    async def get_owner(self, thread_id: str) -> ChatThreadOwner | None: ...

    async def create_owner(self, *, thread_id: str, user_id: int) -> ChatThreadOwner: ...

    async def set_pinned(self, thread_id: str, pinned: bool) -> ChatThreadOwner | None: ...

    async def rename(self, thread_id: str, title: str) -> ChatThreadOwner | None: ...

    async def delete_owner(self, thread_id: str) -> bool: ...

    async def list_owners_for_user(
        self, user_id: int, *, limit: int, offset: int
    ) -> tuple[Sequence[ChatThreadOwner], bool]: ...


class RefreshTokenStore(Protocol):
    """Contract for refresh-token persistence. One live row per user
    issuance — `rotate` updates a row's `jti`/`expires_at` in place rather
    than inserting a new one, so a stale `jti` from an already-rotated or
    revoked token never matches a row again."""

    async def get_by_jti(self, jti: str) -> RefreshToken | None: ...

    async def create(self, *, user_id: int, jti: str, expires_at: datetime) -> RefreshToken: ...

    async def rotate(
        self, token: RefreshToken, *, jti: str, expires_at: datetime
    ) -> RefreshToken: ...

    async def revoke(self, token: RefreshToken) -> None: ...


class ObjectStore(Protocol):
    """Contract for binary blob storage (uploaded images today). Backed by
    RustFS, an S3-compatible self-hosted object store — see
    `storages.rustfs`, the sibling package to `storages.postgres`."""

    async def put(self, key: str, data: bytes, *, content_type: str) -> None: ...

    async def get(self, key: str) -> tuple[bytes, str]: ...


class UploadedFileStore(Protocol):
    """Contract for uploaded-file ownership metadata — which user uploaded
    a given object key, so `GET /files/{key}` can 404 (not 403) on a
    key the caller doesn't own, same existence-hiding pattern as
    `ChatThreadStore.get_owner`."""

    async def create(
        self, *, user_id: int, object_key: str, content_type: str, size_bytes: int
    ) -> UploadedFile: ...

    async def get_by_key(self, object_key: str) -> UploadedFile | None: ...


class ChatCacheStore(Protocol):
    """Contract for the gateway's exact-match reply cache — same method
    shape as `ai_gateway.cache.ChatCache` (matched structurally, so any
    `ChatCacheStore` implementation already satisfies that Protocol without
    importing it). `ai_gateway.gateway.get_gateway()` builds its cache via
    `storages.providers.get_chat_cache_store` — the one deliberate exception
    to `ai_gateway` otherwise not depending on `storages`, justified by
    reusing this project's existing Redis infra instead of a second
    persistence seam. `schema` is the caller's output type for structured
    calls (`None` for plain-text calls) and is part of the cache key, since
    the same messages/model/temperature could be requested under different
    output schemas. Backed by Redis — see `storages.redis`."""

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> AIMessage | BaseModel | None: ...

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> None: ...


class EmbeddingCacheStore(Protocol):
    """Contract for the backend `ai_gateway.cache.SemanticCache` persists/
    looks up embeddings+replies against — same method shape as
    `ai_gateway.cache.EmbeddingCacheStore` (matched structurally, so any
    `EmbeddingCacheStore` implementation already satisfies that Protocol
    without importing it, same pattern as `ChatCacheStore` above).
    `storages.providers.get_embedding_cache_store` is the one deliberate
    exception (alongside `get_chat_cache_store`) to `ai_gateway` otherwise
    not depending on `storages` — a caller (e.g.
    `ai_tutor.tools.escalation.agent`) builds one via that factory and
    injects it into a `SemanticCache`. Backed by Postgres+pgvector — see
    `storages.postgres.PostgresEmbeddingCacheStore`."""

    async def find_similar(
        self, *, namespace: str, embedding: list[float], threshold: float
    ) -> dict | None: ...

    async def save(self, *, namespace: str, embedding: list[float], payload: dict) -> None: ...


class EscalationStore(Protocol):
    """Contract for the generic embedding-cache/audit-trail table backing
    `ai_gateway.cache.SemanticCache` (via `storages.postgres.
    PostgresEmbeddingCacheStore`) — named for its original (and still only)
    caller, the escalation tool group's semantic-reuse check, but
    `reply_schema`/`reply_payload` store the cached reply generically. See
    `storages.postgres.models.ToolEscalation` for field meanings.
    `find_similar` is a best-effort semantic-reuse lookup (brute-force
    cosine similarity in Python, no vector index — see
    `PostgresEscalationStore`), not a guarantee; a caller with no embedding
    available (`ai_gateway.embeddings.embed_text` returned `None`) simply
    skips calling it. `find_similar` never returns a `promoted_at`-set row —
    once a real tool covers a question, it must stop being served from this
    cache. `list_pending`/`mark_promoted`/`delete` back the maintenance CLI
    (`ai_tutor.tools.escalation.admin`, `just list-escalations` /
    `promote-escalation` / `delete-escalation`)."""

    async def save(
        self,
        *,
        tool_group: str,
        question: str,
        model_chain: list[str],
        thinking_budget_tokens: int,
        reply_schema: str,
        reply_payload: dict,
        embedding: list[float] | None,
        thread_id: str | None,
        user_id: int | None,
        request_id: str | None,
    ) -> ToolEscalation: ...

    async def find_similar(
        self, *, tool_group: str, embedding: list[float], threshold: float, limit: int = 500
    ) -> ToolEscalation | None: ...

    async def list_pending(
        self, *, tool_group: str | None = None, limit: int = 50
    ) -> list[ToolEscalation]: ...

    async def mark_promoted(self, escalation_id: str) -> ToolEscalation | None: ...

    async def delete(self, escalation_id: str) -> bool: ...
