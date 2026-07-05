"""Custom FastAPI surface in front of the ai_tutor graph.

Registered in langgraph.json under "http.app", so `langgraph dev` serves it
alongside the standard LangGraph run/stream API. The hints/solution endpoints
invoke `graph` directly (stateless per request). The chat endpoints use
`chat_graph`, a separate compilation of the same graph builder with a
Postgres-backed checkpointer (wired up in `lifespan` below), so a `thread_id`
threads conversation history across calls — and across process restarts —
and the sidebar can list/restore threads.

This module owns app wiring only (logging setup, lifespan, middleware,
routes, static mount) — routes are thin Depends-wiring that delegate to
`ai_tutor.api.service` for the actual request handling.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sse_starlette.sse import EventSourceResponse

from ai_gateway.settings import get_settings as get_gateway_settings
from ai_tutor.agents.ai_tutor.graph import graph, graph_builder
from ai_tutor.api import service
from ai_tutor.api.schemas import ChatRequest, ChatThreadDetail, ChatThreadSummary, QuestionRequest
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput
from ai_tutor.settings import get_settings as get_tutor_settings
from api import router as api_router
from auth import get_current_user
from auth.router import router as auth_router
from middlewares import JWTAuthMiddleware, RequestContextFilter, RequestIDMiddleware
from pkg.logging_utils import configure_app_logging
from storages import ChatThreadStore, ObjectStore, User, get_chat_thread_store, get_object_store
from storages.rustfs import ensure_bucket

# `langgraph dev` configures the root logger (via uvicorn's log_config)
# before importing this module, so plain logging.basicConfig() here would be
# a silent no-op — it only applies handlers when the root logger has none
# yet. Attach our handler/level directly instead so file logging works
# under both `just dev` (langgraph dev) and `just start` (uvicorn on this
# app alone).
_settings = get_gateway_settings()
configure_app_logging(
    log_dir=Path(__file__).resolve().parents[3] / "logs",
    level=_settings.log_level,
    max_bytes=_settings.log_max_bytes,
    backup_count=_settings.log_backup_count,
    filters=[RequestContextFilter()],
)

logger = logging.getLogger(__name__)


# Compiled eagerly with an in-memory checkpointer so the module stays
# importable (and testable via httpx.ASGITransport, which never runs
# `lifespan`) without a live Postgres connection. `lifespan` below recompiles
# this with a Postgres-backed checkpointer under a real server, so chat
# history survives process restarts instead of living only in memory.
chat_graph = graph_builder.compile(checkpointer=InMemorySaver())


@asynccontextmanager
async def lifespan(app: FastAPI):
    global chat_graph
    await ensure_bucket()
    pool = AsyncConnectionPool(
        conninfo=get_tutor_settings().checkpoint_database_url,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    chat_graph = graph_builder.compile(checkpointer=checkpointer)
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="AI Tutor", version="0.1.0", lifespan=lifespan)
# Added in reverse-of-execution order: RequestIDMiddleware must be outermost
# so request_id is set (for logging) before JWTAuthMiddleware runs — and
# Starlette runs the *last*-added middleware first.
app.add_middleware(JWTAuthMiddleware)
app.add_middleware(RequestIDMiddleware)
app.include_router(auth_router)
app.include_router(api_router)

_WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


@app.post("/tutor/hints", response_model=HintOutput)
async def hints(
    body: QuestionRequest,
    current_user: User = Depends(get_current_user),
    object_store: ObjectStore = Depends(get_object_store),
) -> HintOutput:
    return await service.get_hints(body, graph, current_user, object_store)


@app.post("/tutor/solution", response_model=SolutionOutput)
async def solution(
    body: QuestionRequest,
    current_user: User = Depends(get_current_user),
    object_store: ObjectStore = Depends(get_object_store),
) -> SolutionOutput:
    return await service.get_solution(body, graph, current_user, object_store)


@app.post("/tutor/chat/stream")
async def chat_stream(
    body: ChatRequest,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
    object_store: ObjectStore = Depends(get_object_store),
) -> EventSourceResponse:
    thread_id = await service.resolve_chat_thread_id(body, current_user, chat_thread_store)
    state, context = await service.build_chat_state_and_context(body, object_store)
    return EventSourceResponse(
        service.stream_chat_events(chat_graph, thread_id, state, context, current_user)
    )


@app.get("/tutor/chat/threads", response_model=list[ChatThreadSummary])
async def list_chat_threads(
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> list[ChatThreadSummary]:
    return await service.list_chat_threads(chat_graph, current_user, chat_thread_store)


@app.get("/tutor/chat/threads/{thread_id}", response_model=ChatThreadDetail)
async def get_chat_thread(
    thread_id: str,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> ChatThreadDetail:
    return await service.get_chat_thread(chat_graph, thread_id, current_user, chat_thread_store)


# Mounted last (and at "/") so it only catches requests that don't match an
# API route above — Starlette checks routes in registration order. Serves
# the built React app (`cd web && npm run build`); a missing build (e.g.
# fresh checkout without Node) just means "/" 404s, API routes still work.
#
# Skipped under `langgraph dev`: it merges LangGraph's own API routes
# (/assistants, /info, ...) in *after* this app's routes, so a "/" mount
# here would match every path first (Mount matching ignores HTTP method)
# and shadow them, breaking Studio. `langgraph dev` sets this env var —
# it's langgraph-cli's own internal flag (unrelated to the tracing backend).
_RUNNING_UNDER_LANGGRAPH_DEV = os.environ.get("LANGSMITH_LANGGRAPH_API_VARIANT") == "local_dev"
if _WEB_DIST.is_dir() and not _RUNNING_UNDER_LANGGRAPH_DEV:
    app.mount("/", StaticFiles(directory=_WEB_DIST, html=True), name="web")
