"""SQLModel/asyncpg-backed implementation of the `storages.interface`
contracts. Depends on an injected `AsyncSession` — never constructs its own
engine/session, so callers (and tests) control the session's lifetime and
backend (see `storages.providers.get_user_store`, `tests/conftest.py`) —
except `PostgresEmbeddingCacheStore` below, a deliberate exception for the
same reason `storages.providers.get_escalation_store` already is one:
called deep in a tool-execution path with no ambient request-scoped
session to inject.
"""

import logging
from datetime import UTC, datetime
from typing import Any, Sequence

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from pkg.utils import cosine_similarity
from storages.postgres.models import (
    ChatThreadOwner,
    RefreshToken,
    ToolEscalation,
    UploadedFile,
    User,
)
from storages.postgres.session import get_engine

logger = logging.getLogger(__name__)


class PostgresUserStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, user_id: int) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_email(self, email: str) -> User | None:
        result = await self._session.exec(select(User).where(User.email == email))
        return result.first()

    async def create(self, *, email: str, password: str) -> User:
        user = User(email=email, password=password)
        self._session.add(user)
        await self._session.commit()
        await self._session.refresh(user)
        return user


class PostgresChatThreadStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_owner(self, thread_id: str) -> ChatThreadOwner | None:
        return await self._session.get(ChatThreadOwner, thread_id)

    async def create_owner(self, *, thread_id: str, user_id: int) -> ChatThreadOwner:
        owner = ChatThreadOwner(thread_id=thread_id, user_id=user_id)
        self._session.add(owner)
        await self._session.commit()
        return owner

    async def set_pinned(self, thread_id: str, pinned: bool) -> ChatThreadOwner | None:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return None
        owner.pinned_at = datetime.now(UTC).replace(tzinfo=None) if pinned else None
        self._session.add(owner)
        await self._session.commit()
        await self._session.refresh(owner)
        return owner

    async def rename(self, thread_id: str, title: str) -> ChatThreadOwner | None:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return None
        owner.custom_title = title
        self._session.add(owner)
        await self._session.commit()
        await self._session.refresh(owner)
        return owner

    async def delete_owner(self, thread_id: str) -> bool:
        owner = await self._session.get(ChatThreadOwner, thread_id)
        if owner is None:
            return False
        await self._session.delete(owner)
        await self._session.commit()
        return True

    async def list_owners_for_user(
        self, user_id: int, *, limit: int, offset: int
    ) -> tuple[Sequence[ChatThreadOwner], bool]:
        # Pinned threads first (most-recently-pinned first), then
        # everything else newest-created first. Fetches one extra row to
        # answer `has_more` without a second COUNT(*) query.
        result = await self._session.exec(
            select(ChatThreadOwner)
            .where(ChatThreadOwner.user_id == user_id)
            .order_by(
                sa.nullslast(ChatThreadOwner.pinned_at.desc()), ChatThreadOwner.created_at.desc()
            )
            .limit(limit + 1)
            .offset(offset)
        )
        owners = result.all()
        return owners[:limit], len(owners) > limit


class PostgresRefreshTokenStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_jti(self, jti: str) -> RefreshToken | None:
        result = await self._session.exec(select(RefreshToken).where(RefreshToken.jti == jti))
        return result.first()

    async def create(self, *, user_id: int, jti: str, expires_at: datetime) -> RefreshToken:
        token = RefreshToken(user_id=user_id, jti=jti, expires_at=expires_at)
        self._session.add(token)
        await self._session.commit()
        await self._session.refresh(token)
        return token

    async def rotate(self, token: RefreshToken, *, jti: str, expires_at: datetime) -> RefreshToken:
        token.jti = jti
        token.expires_at = expires_at
        token.updated_at = datetime.now(UTC).replace(tzinfo=None)
        self._session.add(token)
        await self._session.commit()
        await self._session.refresh(token)
        return token

    async def revoke(self, token: RefreshToken) -> None:
        token.revoked_at = datetime.now(UTC).replace(tzinfo=None)
        self._session.add(token)
        await self._session.commit()


class PostgresUploadedFileStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self, *, user_id: int, object_key: str, content_type: str, size_bytes: int
    ) -> UploadedFile:
        uploaded = UploadedFile(
            user_id=user_id, object_key=object_key, content_type=content_type, size_bytes=size_bytes
        )
        self._session.add(uploaded)
        await self._session.commit()
        await self._session.refresh(uploaded)
        return uploaded

    async def get_by_key(self, object_key: str) -> UploadedFile | None:
        result = await self._session.exec(
            select(UploadedFile).where(UploadedFile.object_key == object_key)
        )
        return result.first()


class PostgresEscalationStore:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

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
    ) -> ToolEscalation:
        escalation = ToolEscalation(
            tool_group=tool_group,
            question=question,
            model_chain=model_chain,
            thinking_budget_tokens=thinking_budget_tokens,
            reply_schema=reply_schema,
            reply_payload=reply_payload,
            embedding=embedding,
            thread_id=thread_id,
            user_id=user_id,
            request_id=request_id,
        )
        self._session.add(escalation)
        await self._session.commit()
        await self._session.refresh(escalation)
        return escalation

    async def find_similar(
        self, *, tool_group: str, embedding: list[float], threshold: float, limit: int = 500
    ) -> ToolEscalation | None:
        # `embedding` is a real pgvector `vector(EMBEDDING_DIM)` column on
        # Postgres (see `EmbeddingType`), so the similarity search runs as a
        # SQL cosine-distance query there instead of pulling rows into
        # Python. SQLite (the test suite's in-memory engine) has no pgvector
        # extension — `EmbeddingType` falls back to plain JSON there, so this
        # branch falls back to the same Python brute-force comparison this
        # store used before pgvector.
        dialect = self._session.bind.dialect.name if self._session.bind is not None else ""
        if dialect == "postgresql":
            return await self._find_similar_pgvector(
                tool_group=tool_group, embedding=embedding, threshold=threshold, limit=limit
            )
        return await self._find_similar_in_python(
            tool_group=tool_group, embedding=embedding, threshold=threshold, limit=limit
        )

    async def _find_similar_pgvector(
        self, *, tool_group: str, embedding: list[float], threshold: float, limit: int
    ) -> ToolEscalation | None:
        # pgvector's cosine_distance is `1 - cosine_similarity` — smaller is
        # more similar, so the equivalent of `score >= threshold` is
        # `distance <= 1 - threshold`. ORDER BY the index-backed distance
        # expression and take the single closest row rather than pulling
        # `limit` rows, since SQL can now do the ranking itself.
        distance = ToolEscalation.embedding.cosine_distance(embedding)
        result = await self._session.execute(
            sa.select(ToolEscalation, distance.label("distance"))
            .where(
                ToolEscalation.tool_group == tool_group,
                ToolEscalation.promoted_at.is_(None),
                ToolEscalation.embedding.is_not(None),
            )
            .order_by(distance)
            .limit(1)
        )
        row = result.first()
        if row is None:
            return None
        best, best_distance = row
        if best_distance <= 1 - threshold:
            return best
        return None

    async def _find_similar_in_python(
        self, *, tool_group: str, embedding: list[float], threshold: float, limit: int
    ) -> ToolEscalation | None:
        # Filtering `embedding IS NOT NULL` at the SQL level is skipped —
        # a JSON column's null semantics aren't identical between SQLite
        # (used by the test suite) and Postgres, so this filters in Python
        # instead, on the same bounded row set. `promoted_at` is a plain
        # DateTime column (normal NULL semantics on both backends), so that
        # exclusion stays in SQL: a promoted row means a real tool now
        # covers this question, so it must stop being served from the
        # reuse cache — otherwise a similar future question would keep
        # getting the old escalation answer instead of ever reaching the
        # new tool.
        result = await self._session.exec(
            select(ToolEscalation)
            .where(ToolEscalation.tool_group == tool_group, ToolEscalation.promoted_at.is_(None))
            .order_by(sa.desc(ToolEscalation.created_at))
            .limit(limit)
        )
        best: ToolEscalation | None = None
        best_score = 0.0
        for row in result.all():
            if row.embedding is None:
                continue
            score = cosine_similarity(embedding, row.embedding)
            if score > best_score:
                best_score, best = score, row
        if best is not None and best_score >= threshold:
            return best
        return None

    async def list_pending(
        self, *, tool_group: str | None = None, limit: int = 50
    ) -> list[ToolEscalation]:
        stmt = select(ToolEscalation).where(ToolEscalation.promoted_at.is_(None))
        if tool_group is not None:
            stmt = stmt.where(ToolEscalation.tool_group == tool_group)
        result = await self._session.exec(
            stmt.order_by(sa.desc(ToolEscalation.created_at)).limit(limit)
        )
        return list(result.all())

    async def mark_promoted(self, escalation_id: str) -> ToolEscalation | None:
        escalation = await self._session.get(ToolEscalation, escalation_id)
        if escalation is None:
            return None
        escalation.promoted_at = datetime.now(UTC).replace(tzinfo=None)
        self._session.add(escalation)
        await self._session.commit()
        await self._session.refresh(escalation)
        return escalation

    async def delete(self, escalation_id: str) -> bool:
        escalation = await self._session.get(ToolEscalation, escalation_id)
        if escalation is None:
            return False
        await self._session.delete(escalation)
        await self._session.commit()
        return True


class PostgresEmbeddingCacheStore:
    """`storages.interface.EmbeddingCacheStore` backed by the same
    pgvector-backed `tool_escalations` table as `PostgresEscalationStore`
    (which this class composes internally, one per call) — the one
    Postgres table this project already has for embedding-similarity
    lookups, reused here rather than building a second one. `tool_group`
    scopes the underlying table (an audit-trail/admin-review namespace, see
    `ToolEscalation`) and is bound at construction, one instance per logical
    call, along with the extra fields the generic `EmbeddingCacheStore`
    contract has no room for: the question text, the model chain/thinking
    budget that will answer it, and request tracing ids — the caller reads
    these from `middlewares.request_id`'s context vars and passes them in
    (this module can't import `middlewares` itself: `middlewares` imports
    `auth`, which imports `storages`, so that import would be circular).
    `namespace` (per-call, from `ai_gateway.cache.SemanticCache`) is the
    schema class name — stored as `reply_schema` and checked back on
    lookup, so a hit is never returned for the wrong output shape even if
    `tool_group` ever mixes schema types. Best-effort like the store it
    wraps: a lookup/save failure degrades to "always miss," never an error
    surfaced to the caller.

    Opens its own session per call rather than taking one injected — see
    the module docstring for why, same reasoning as
    `storages.providers.get_escalation_store`.
    """

    def __init__(
        self,
        *,
        tool_group: str,
        question: str,
        model_chain: list[str],
        thinking_budget_tokens: int,
        thread_id: str | None = None,
        user_id: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self._tool_group = tool_group
        self._question = question
        self._model_chain = model_chain
        self._thinking_budget_tokens = thinking_budget_tokens
        self._thread_id = thread_id
        self._user_id = user_id
        self._request_id = request_id

    def _session_factory(self) -> async_sessionmaker:
        return async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)

    async def find_similar(
        self, *, namespace: str, embedding: list[float], threshold: float
    ) -> dict[str, Any] | None:
        try:
            async with self._session_factory()() as session:
                hit = await PostgresEscalationStore(session).find_similar(
                    tool_group=self._tool_group, embedding=embedding, threshold=threshold
                )
        except Exception as exc:  # noqa: BLE001 — best-effort, caller just misses
            logger.warning("PostgresEmbeddingCacheStore: reuse lookup failed: %s", exc)
            return None
        if hit is None or hit.reply_schema != namespace:
            return None
        return hit.reply_payload

    async def save(
        self, *, namespace: str, embedding: list[float], payload: dict[str, Any]
    ) -> None:
        try:
            async with self._session_factory()() as session:
                await PostgresEscalationStore(session).save(
                    tool_group=self._tool_group,
                    question=self._question,
                    model_chain=self._model_chain,
                    thinking_budget_tokens=self._thinking_budget_tokens,
                    reply_schema=namespace,
                    reply_payload=payload,
                    embedding=embedding,
                    thread_id=self._thread_id,
                    user_id=self._user_id,
                    request_id=self._request_id,
                )
        except Exception as exc:  # noqa: BLE001 — persistence is best-effort, never blocks the reply
            logger.warning("PostgresEmbeddingCacheStore: persistence failed: %s", exc)
