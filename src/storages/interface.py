"""Storage interfaces — the contract callers (e.g. `auth`) depend on instead
of a concrete database/ORM. Same shape as `ai_gateway.cache.ChatCache` /
`ai_gateway.tracing.GatewayTracer`: a `Protocol`, injected in rather than
imported concretely, so a caller (or a test) can swap the backend without
touching call sites. `storages.postgres` is the only implementation today.
"""

from datetime import datetime
from typing import Protocol

from storages.postgres.models import ChatThreadOwner, RefreshToken, User


class UserStore(Protocol):
    """Contract for user account persistence."""

    async def get_by_id(self, user_id: int) -> User | None: ...

    async def get_by_email(self, email: str) -> User | None: ...

    async def create(self, *, email: str, hashed_password: str) -> User: ...


class ChatThreadStore(Protocol):
    """Contract for chat-thread ownership persistence."""

    async def get_owner(self, thread_id: str) -> ChatThreadOwner | None: ...

    async def create_owner(self, *, thread_id: str, user_id: int) -> ChatThreadOwner: ...

    async def list_thread_ids_for_user(self, user_id: int) -> set[str]: ...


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
