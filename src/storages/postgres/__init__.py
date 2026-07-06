"""Postgres/SQLModel-backed implementation of the `storages.interface`
contracts. Everything specific to this backend — the ORM tables, the async
engine/session, connection settings, and the concrete store classes — lives
here so it can be swapped for a different backend without touching
`storages.interface` or any caller outside `storages/`.
"""

from storages.postgres.models import (
    ChatThreadOwner,
    RefreshToken,
    SemanticCacheEntry,
    ToolEscalation,
    UploadedFile,
    User,
)
from storages.postgres.session import get_engine, get_session
from storages.postgres.settings import StorageSettings, get_storage_settings
from storages.postgres.store import (
    PostgresChatThreadStore,
    PostgresEmbeddingCacheStore,
    PostgresEscalationStore,
    PostgresRefreshTokenStore,
    PostgresSemanticCacheStore,
    PostgresUploadedFileStore,
    PostgresUserStore,
)

__all__ = [
    "ChatThreadOwner",
    "PostgresChatThreadStore",
    "PostgresEmbeddingCacheStore",
    "PostgresEscalationStore",
    "PostgresRefreshTokenStore",
    "PostgresSemanticCacheStore",
    "PostgresUploadedFileStore",
    "PostgresUserStore",
    "RefreshToken",
    "SemanticCacheEntry",
    "StorageSettings",
    "ToolEscalation",
    "UploadedFile",
    "User",
    "get_engine",
    "get_session",
    "get_storage_settings",
]
