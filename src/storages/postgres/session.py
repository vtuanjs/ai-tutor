"""Async SQLAlchemy engine/session for Postgres-backed storage."""

from collections.abc import AsyncGenerator
from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.postgres.settings import get_storage_settings


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(get_storage_settings().database_url)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    session_factory = async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session
