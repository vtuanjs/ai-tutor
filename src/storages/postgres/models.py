"""Persisted tables. SQLModel classes double as the Pydantic schema that
would otherwise be hand-written for these, per the "everything crossing a
boundary is a typed model" style rule.
"""

from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel

from pkg.utils import uuid7

# nomic-embed-text's output dimension (ai_gateway.embeddings' default
# embedding model) — pgvector's `vector` column type is fixed-dimension, so
# this must match whatever model Settings.embedding_model_chain resolves to.
EMBEDDING_DIM = 768

# `ToolEscalation.embedding`'s column type: a pgvector `vector(EMBEDDING_DIM)`
# on Postgres — enabling `PostgresEscalationStore.find_similar` to run its
# cosine-distance comparison in SQL instead of pulling rows into Python —
# falling back to plain JSON on any other dialect. `with_variant` (not a
# `TypeDecorator`) is required here: pgvector's `cosine_distance`/etc. are
# defined on `Vector`'s comparator, and only `with_variant` preserves a
# type's own comparator for query construction while swapping the
# dialect-level column type — a `TypeDecorator` would use its own generic
# comparator instead and lose `cosine_distance`. SQLite (the in-memory
# engine `tests/conftest.py` uses for every Postgres-backed test per this
# project's testing rule) has no pgvector extension, so tests exercise the
# JSON fallback path instead.
EmbeddingType = Vector(EMBEDDING_DIM).with_variant(JSON(), "sqlite")


def _utcnow() -> datetime:
    # Naive UTC, not aware — matches the `TIMESTAMP WITHOUT TIME ZONE`
    # columns Alembic generates from this field's plain `datetime` type;
    # asyncpg rejects mixing aware and naive values in the same column.
    return datetime.now(UTC).replace(tzinfo=None)


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    password: str
    is_active: bool = True
    created_at: datetime = Field(default_factory=_utcnow)


class ChatThreadOwner(SQLModel, table=True):
    """Maps a LangGraph chat `thread_id` to the user who started it, so
    `/tutor/chat/*` can scope listing/reading to the caller — the
    checkpointer itself has no notion of ownership. The sidebar's ordering
    is a real `ORDER BY pinned_at DESC NULLS LAST, created_at DESC
    LIMIT/OFFSET` SQL query (`PostgresChatThreadStore.list_owners_for_user`)
    rather than sorting in application code: pinned threads (`pinned_at` set
    via `set_pinned`) float to the top, most-recently-pinned first, then
    everything else newest-created first."""

    __tablename__ = "chat_thread_owners"

    thread_id: str = Field(primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    created_at: datetime = Field(default_factory=_utcnow, index=True)
    pinned_at: datetime | None = Field(default=None, index=True)
    custom_title: str | None = Field(default=None)


class RefreshToken(SQLModel, table=True):
    """Tracks the currently-valid refresh token issued to a user. The token
    itself is a signed JWT (verified without a DB lookup); this row only
    tracks its `jti` so a presented token can be checked for revocation and
    rotated in place on `/auth/refresh` — one live row per issuance, not an
    audit trail of every past token."""

    __tablename__ = "refresh_tokens"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    jti: str = Field(index=True)
    expires_at: datetime
    revoked_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class UploadedFile(SQLModel, table=True):
    """Ownership metadata for a blob in the `ObjectStore` (RustFS today).
    The bytes themselves never touch Postgres — only who uploaded which
    object key, so `GET /files/{key}` can scope access to the
    uploader."""

    __tablename__ = "uploaded_files"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    object_key: str = Field(unique=True, index=True)
    content_type: str
    size_bytes: int
    created_at: datetime = Field(default_factory=_utcnow)


class ToolEscalation(SQLModel, table=True):
    """A generic embedding-similarity cache entry with an audit trail,
    named for its original (and still only) caller — a computational
    question none of the domain tool groups could answer with their own
    tools, and the stronger-model, thinking-mode answer generated instead
    (`ai_tutor.tools.escalation`). `reply_schema`/`reply_payload` store the
    cached reply generically (the output-model's class name + its
    `model_dump(mode="json")`), so this table can back any
    `ai_gateway.cache.SemanticCache` use, not just escalation's — see
    `storages.postgres.PostgresEmbeddingCacheStore`. `tool_group` scopes
    lookups/listing (today always `"escalation"`, but any caller-chosen
    namespace works). Reviewed later to decide whether a recurring gap
    deserves a real tool — `promoted_at` marks that decision, so `WHERE
    promoted_at IS NULL` finds the backlog. Before that, `embedding` lets a
    semantically similar future question reuse this row's answer instead of
    paying for another expensive call (see
    `PostgresEscalationStore.find_similar`) — a pgvector `vector(EMBEDDING_DIM)`
    column on Postgres (`EmbeddingType`), so that lookup runs as a SQL
    cosine-distance query instead of pulling rows into Python. `reply_payload`/
    `model_chain` are plain `JSON` columns (not Postgres `ARRAY`/native JSONB
    quirks) so this table also works against the in-memory SQLite engine
    `tests/conftest.py` uses for every other Postgres-backed test."""

    __tablename__ = "tool_escalations"

    id: str = Field(default_factory=uuid7, primary_key=True)
    tool_group: str = Field(index=True)
    question: str
    model_chain: list[str] = Field(sa_column=Column(JSON, nullable=False))
    thinking_budget_tokens: int
    reply_schema: str
    reply_payload: dict = Field(sa_column=Column(JSON, nullable=False))
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(EmbeddingType, nullable=True)
    )
    thread_id: str | None = Field(default=None)
    user_id: int | None = Field(default=None)
    request_id: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=_utcnow, index=True)
    promoted_at: datetime | None = Field(default=None)
