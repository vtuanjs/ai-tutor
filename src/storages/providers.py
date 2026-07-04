"""FastAPI dependency providers: the single place that decides which
`storages.interface` implementation backs the app. Callers (e.g.
`auth.dependencies`, `ai_tutor.api.app`) depend on `UserStore`/
`ChatThreadStore` — never on `PostgresUserStore` or a session directly — so
swapping backends or substituting a fake in tests means overriding these two
functions, not touching every call site.
"""

from fastapi import Depends
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.interface import ChatThreadStore, UserStore
from storages.postgres import PostgresChatThreadStore, PostgresUserStore, get_session


async def get_user_store(session: AsyncSession = Depends(get_session)) -> UserStore:
    return PostgresUserStore(session)


async def get_chat_thread_store(session: AsyncSession = Depends(get_session)) -> ChatThreadStore:
    return PostgresChatThreadStore(session)
