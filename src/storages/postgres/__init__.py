"""Postgres/SQLModel-backed implementation of the `storages.interface`
contracts. Everything specific to this backend — the ORM tables, the async
engine/session, connection settings, and the concrete store classes — lives
here so it can be swapped for a different backend without touching
`storages.interface` or any caller outside `storages/`.
"""

from storages.postgres.models import (
    AiTool,
    AiToolExemplar,
    AiToolDomain,
    AiToolDomainExemplar,
    ChatThreadOwner,
    EscalationStatus,
    ExampleOutputField,
    FewShotExample,
    RefreshToken,
    SemanticCacheEntry,
    ToolEscalation,
    UploadedFile,
    User,
    UserType,
)
from storages.postgres.session import get_engine, get_session, new_session_factory
from storages.postgres.settings import StorageSettings, get_storage_settings
from storages.postgres.store import (
    PostgresChatThreadStore,
    PostgresEmbeddingCacheStore,
    PostgresEscalationStore,
    PostgresFewShotExampleStore,
    PostgresRefreshTokenStore,
    PostgresSemanticCacheStore,
    PostgresToolCatalogStore,
    PostgresToolDomainCatalogStore,
    PostgresUploadedFileStore,
    PostgresUserStore,
)

__all__ = [
    "AiTool",
    "AiToolExemplar",
    "AiToolDomain",
    "AiToolDomainExemplar",
    "ChatThreadOwner",
    "EscalationStatus",
    "ExampleOutputField",
    "FewShotExample",
    "PostgresChatThreadStore",
    "PostgresEmbeddingCacheStore",
    "PostgresEscalationStore",
    "PostgresFewShotExampleStore",
    "PostgresRefreshTokenStore",
    "PostgresSemanticCacheStore",
    "PostgresToolCatalogStore",
    "PostgresToolDomainCatalogStore",
    "PostgresUploadedFileStore",
    "PostgresUserStore",
    "RefreshToken",
    "SemanticCacheEntry",
    "StorageSettings",
    "ToolEscalation",
    "UploadedFile",
    "User",
    "UserType",
    "get_engine",
    "get_session",
    "get_storage_settings",
    "new_session_factory",
]
