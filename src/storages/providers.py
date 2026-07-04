"""FastAPI dependency providers: the single place that decides which
`storages.interface` implementation backs the app. Callers (e.g.
`auth.dependencies`, `ai_tutor.api.app`) depend on `UserStore`/
`ChatThreadStore`/`RefreshTokenStore` — never on `PostgresUserStore` or a
session directly — so swapping backends or substituting a fake in tests
means overriding these functions, not touching every call site.
"""

from fastapi import Depends
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.interface import (
    ChatThreadStore,
    ObjectStore,
    RefreshTokenStore,
    UploadedFileStore,
    UserStore,
)
from storages.postgres import (
    PostgresChatThreadStore,
    PostgresRefreshTokenStore,
    PostgresUploadedFileStore,
    PostgresUserStore,
    get_session,
)
from storages.rustfs import RustfsObjectStore, get_boto_session


async def get_user_store(session: AsyncSession = Depends(get_session)) -> UserStore:
    return PostgresUserStore(session)


async def get_chat_thread_store(session: AsyncSession = Depends(get_session)) -> ChatThreadStore:
    return PostgresChatThreadStore(session)


async def get_refresh_token_store(
    session: AsyncSession = Depends(get_session),
) -> RefreshTokenStore:
    return PostgresRefreshTokenStore(session)


async def get_uploaded_file_store(
    session: AsyncSession = Depends(get_session),
) -> UploadedFileStore:
    return PostgresUploadedFileStore(session)


async def get_object_store() -> ObjectStore:
    return RustfsObjectStore(get_boto_session())
