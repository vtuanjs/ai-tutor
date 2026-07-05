"""SQLModel/asyncpg-backed implementation of the `storages.interface`
contracts. Depends on an injected `AsyncSession` — never constructs its own
engine/session, so callers (and tests) control the session's lifetime and
backend (see `storages.providers.get_user_store`, `tests/conftest.py`).
"""

from datetime import UTC, datetime
from typing import Sequence

import sqlalchemy as sa
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.postgres.models import ChatThreadOwner, RefreshToken, UploadedFile, User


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
