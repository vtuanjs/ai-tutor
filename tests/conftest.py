"""Shared fixtures for API-level tests: an in-memory SQLite DB (no real
Postgres, no network — same rule the LLM-stubbing tests already follow) and
an httpx client wired to the ASGI app with that DB substituted in for
`storages.get_session`. Overriding `get_session` (rather than `get_user_store`/
`get_chat_thread_store` directly) exercises the same dependency chain the
real app uses — `storages.providers` still builds the Postgres-backed store,
just on top of a swapped-out session."""

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from ai_tutor.api import app as app_module
from auth.settings import get_auth_settings
from storages import get_object_store, get_session


class FakeObjectStore:
    """In-memory stand-in for `storages.interface.ObjectStore` — no real
    RustFS/network in tests, same rule the LLM-stubbing tests already
    follow."""

    def __init__(self) -> None:
        self._blobs: dict[str, tuple[bytes, str]] = {}

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        self._blobs[key] = (data, content_type)

    async def get(self, key: str) -> tuple[bytes, str]:
        return self._blobs[key]


@pytest.fixture(autouse=True)
def _disable_secure_cookies(monkeypatch):
    """The refresh-token cookie is marked `Secure` in production, which
    httpx's cookie jar (correctly) refuses to resend over the plain-http
    `base_url` the `client` fixture uses. Force it off for the test run only
    — `_env_file=None` semantics aren't available here since the app reads
    the cached global settings, so this monkeypatches the env var instead."""
    monkeypatch.setenv("SECURE_COOKIES", "false")
    get_auth_settings.cache_clear()
    yield
    get_auth_settings.cache_clear()


@pytest.fixture(autouse=True)
def _no_real_tool_routing_by_default(monkeypatch):
    """`ai_tutor.tools.router.ToolRouter` now always runs full 2-layer
    routing (no per-task domain allowlist to short-circuit it) whenever a
    flow calls it with no raw-tool-name override — which, unstubbed, would
    hit the real `embed_text` (loads the actual sentence-transformers model)
    and real Postgres catalog stores for every test that doesn't otherwise
    exercise tool routing. Both `ToolGroupCatalogStore.retrieve` and
    `ToolCatalogStore.retrieve` early-return `[]` when `embedding is None`,
    before ever touching a session/query — so stubbing just `embed_text` to
    return `None` makes routing deterministically degrade to "no group
    found" (escalation-only) everywhere, no real I/O, no need to also stub
    the catalog-store providers. `tests/test_tool_router.py` monkeypatches
    `embed_text` again with a real-vector stub to exercise actual routing,
    which simply overrides this default within that test."""

    async def _no_embedding(_text: str):
        return None

    monkeypatch.setattr("ai_tutor.tools.router.embed_text", _no_embedding)


@pytest.fixture
async def sqlite_engine():
    """In-memory SQLite engine with every table created — the storage-layer
    tests' stand-in for Postgres (no real DB, no network). `StaticPool` keeps
    a single connection so data written through one session is visible to the
    next, which the `PostgresEmbeddingCacheStore` tests (own session per call)
    rely on."""
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def sqlite_session_factory(sqlite_engine):
    return async_sessionmaker(sqlite_engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
async def db_session_factory(sqlite_session_factory):
    async def _get_session():
        async with sqlite_session_factory() as session:
            yield session

    app_module.app.dependency_overrides[get_session] = _get_session
    yield sqlite_session_factory
    app_module.app.dependency_overrides.pop(get_session, None)


@pytest.fixture
def fake_object_store():
    store = FakeObjectStore()
    app_module.app.dependency_overrides[get_object_store] = lambda: store
    yield store
    app_module.app.dependency_overrides.pop(get_object_store, None)


@pytest.fixture
async def client(db_session_factory, fake_object_store):
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def auth_headers(client):
    """Registers and logs in a fresh test user, returns its Authorization header."""
    await client.post(
        "/auth/register", json={"email": "student@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "student@example.com", "password": "password123"}
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def admin_headers(client, db_session_factory):
    """Registers a user, promotes it to ADMIN directly in the shared in-memory
    DB (registration always creates a USER), then logs in — the seed-only
    admin bootstrap has no HTTP promotion path, so tests set the role at the
    storage layer."""
    from sqlmodel import select

    from storages import User, UserType

    email = "admin@example.com"
    await client.post("/auth/register", json={"email": email, "password": "password123"})
    async with db_session_factory() as session:
        user = (await session.exec(select(User).where(User.email == email))).one()
        user.type = UserType.ADMIN
        session.add(user)
        await session.commit()
    response = await client.post("/auth/login", json={"email": email, "password": "password123"})
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
