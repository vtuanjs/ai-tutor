"""Custom FastAPI surface in front of the ai_tutor graph.

Registered in langgraph.json under "http.app", so `langgraph dev` serves it
alongside the standard LangGraph run/stream API. The hints/solution endpoints
invoke `graph` directly (stateless per request). The chat endpoints use
`chat_graph`, a separate compilation of the same graph builder with a
Postgres-backed checkpointer (wired up in `lifespan` below), so a `thread_id`
threads conversation history across calls — and across process restarts —
and the sidebar can list/restore threads.
"""

import json
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ai_tutor.agents.ai_tutor.graph import graph, graph_builder
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_gateway import GatewayError, get_gateway
from ai_gateway.settings import get_settings
from auth import get_current_user
from auth.router import router as auth_router
from middlewares import (
    JWTAuthMiddleware,
    RequestContextFilter,
    RequestIDMiddleware,
    thread_id_var,
    user_id_var,
)
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput
from pkg.utils import uuid7
from storages import ChatThreadStore, User, get_chat_thread_store

_LOG_DIR = Path(__file__).resolve().parents[3] / "logs"
_LOG_DIR.mkdir(exist_ok=True)
_LOG_FILE = _LOG_DIR / "app.log"
_LOG_FORMAT = (
    "%(asctime)s %(levelname)s %(name)s "
    "[request_id=%(request_id)s thread_id=%(thread_id)s user_id=%(user_id)s] %(message)s"
)

# Third-party/runtime loggers that are chatty at INFO/DEBUG and never useful
# for tracing a student's request — capped at WARNING regardless of
# LOG_LEVEL so app.log stays focused on our own request/gateway/tool events.
_NOISY_LOGGERS = (
    "httpcore",
    "httpx",
    "urllib3",
    "watchfiles",
    "langfuse",
    "asyncio",
    "sse_starlette",
    "langgraph",
    "langgraph_api",
    "langgraph_runtime",
    "langgraph_runtime_inmem",
    "langgraph_cli",
    "browser_opener",
)


def _configure_handler(handler: logging.Handler) -> None:
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(RequestContextFilter())
    _root_logger.addHandler(handler)


# `langgraph dev` configures the root logger (via uvicorn's log_config) before
# importing this module, so plain logging.basicConfig() here is a silent
# no-op — it only applies handlers when the root logger has none yet. Attach
# our handler/level directly instead so file logging works under both
# `just dev` (langgraph dev) and `just start` (uvicorn on this app alone).
_root_logger = logging.getLogger()
_root_logger.setLevel(get_settings().log_level.upper())
for _name in _NOISY_LOGGERS:
    logging.getLogger(_name).setLevel(logging.WARNING)
if not any(
    isinstance(h, logging.FileHandler) and h.baseFilename == str(_LOG_FILE.resolve())
    for h in _root_logger.handlers
):
    if not _root_logger.handlers:
        # No pre-existing console handler (e.g. `just start`) — add one so
        # console output isn't lost, stamped with the same request/thread ids.
        _configure_handler(logging.StreamHandler())
    _configure_handler(logging.FileHandler(_LOG_FILE, mode="a", encoding="utf-8"))

logger = logging.getLogger(__name__)

# Splits a reply into word-sized, whitespace-preserving chunks for SSE
# streaming (the reply itself is generated in one shot, not token-by-token —
# see chat_stream's docstring).
_CHUNK_RE = re.compile(r"\S+\s*")

# Sidebar thread titles are derived from the first user message; keep them
# short enough to fit a single line in the list.
_THREAD_TITLE_MAX_LEN = 60

# Plain psycopg DSN for the checkpoint tables (langgraph-checkpoint-postgres
# uses psycopg directly, not SQLAlchemy) — separate from storages'
# DATABASE_URL (an SQLAlchemy "+asyncpg" DSN for the ORM-backed User/
# ChatThreadOwner tables) even though both point at the same Postgres
# instance by default. Defaults to the docker-compose Postgres from `just up`.
_CHECKPOINT_DATABASE_URL = os.environ.get(
    "CHECKPOINT_DATABASE_URL", "postgresql://ai_tutor:ai_tutor@localhost:5433/ai_tutor"
)

# Compiled eagerly with an in-memory checkpointer so the module stays
# importable (and testable via httpx.ASGITransport, which never runs
# `lifespan`) without a live Postgres connection. `lifespan` below recompiles
# this with a Postgres-backed checkpointer under a real server, so chat
# history survives process restarts instead of living only in memory.
chat_graph = graph_builder.compile(checkpointer=InMemorySaver())


@asynccontextmanager
async def lifespan(app: FastAPI):
    global chat_graph
    pool = AsyncConnectionPool(
        conninfo=_CHECKPOINT_DATABASE_URL,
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

_WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


def _langfuse_callbacks() -> list:
    """Node/tool-call tracing for graph invocations, via Langfuse's LangChain
    callback handler. Only attached when Langfuse cloud creds are set
    (LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY/LANGFUSE_BASE_URL) — otherwise
    this is a no-op, same "keyless = free local dev" pattern as the model
    providers in ai_gateway.settings."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return []
    return [LangfuseCallbackHandler()]


class QuestionRequest(BaseModel):
    question: str
    student_attempt: str | None = None


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatThreadSummary(BaseModel):
    thread_id: str
    title: str
    updated_at: str


class ChatThreadDetail(BaseModel):
    thread_id: str
    messages: list[ChatMessage]


@app.get("/health")
async def health() -> dict:
    """Liveness + circuit breaker states for each provider seen so far."""
    return {"status": "ok", "circuits": get_gateway().breaker_states()}


@app.post("/tutor/hints", response_model=HintOutput)
async def hints(
    body: QuestionRequest, current_user: User = Depends(get_current_user)
) -> HintOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(
        routing_command=RoutingCommand.HINT,
        question=body.question,
        student_attempt=body.student_attempt,
    )
    result = await _invoke(state, user_id=current_user.id)
    return result["hints"]


@app.post("/tutor/solution", response_model=SolutionOutput)
async def solution(
    body: QuestionRequest, current_user: User = Depends(get_current_user)
) -> SolutionOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(routing_command=RoutingCommand.SOLUTION, question=body.question)
    result = await _invoke(state, user_id=current_user.id)
    return result["solution"]


@app.post("/tutor/chat/stream")
async def chat_stream(
    body: ChatRequest,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> EventSourceResponse:
    """Stream a chat reply over SSE.

    Runs the full `chat` graph node (history, guardrails, memory, tool loop)
    keyed on `thread_id` — the client passes back the id from the first
    reply's "thread" event so follow-up turns see prior messages via the
    graph's checkpointer. The reply text itself is generated in one call
    then chunked for the client rather than streamed token-by-token, since
    the tool loop needs a complete response to decide whether to call a
    tool — but progress through that call (thinking, delegating to a
    sub-agent, calling a tool, answering) is streamed live as "status"
    events via the flow's `emit_status` (`ai_tutor.status`), which LangGraph
    carries out through the custom stream channel.
    """
    user_id_var.set(str(current_user.id))
    if body.thread_id:
        thread_id = body.thread_id
        owner = await chat_thread_store.get_owner(thread_id)
        if owner is not None and owner.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Thread does not belong to this user")
        if owner is None:
            await chat_thread_store.create_owner(thread_id=thread_id, user_id=current_user.id)
    else:
        thread_id = uuid7()
        await chat_thread_store.create_owner(thread_id=thread_id, user_id=current_user.id)
    thread_id_var.set(thread_id)
    config = {"configurable": {"thread_id": thread_id}, "callbacks": _langfuse_callbacks()}
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content=body.message)]
    )

    async def event_source():
        logger.debug("chat_stream: emitting thread event thread_id=%s", thread_id)
        yield {"event": "thread", "data": thread_id}
        final_messages: list[BaseMessage] | None = None
        try:
            # Group every trace for this thread (across turns) into one
            # Langfuse session, so a conversation reads as a single timeline
            # instead of one disconnected trace per turn.
            with propagate_attributes(session_id=thread_id, user_id=str(current_user.id)):
                async for mode, payload in chat_graph.astream(
                    state, config, stream_mode=["custom", "updates"]
                ):
                    if mode == "custom":
                        yield {"event": "status", "data": json.dumps(payload)}
                    else:
                        for node_update in payload.values():
                            if "messages" in node_update:
                                final_messages = node_update["messages"]
        except GatewayError as exc:
            logger.debug("chat_stream: emitting error event: %s", exc)
            yield {"event": "error", "data": str(exc)}
            return
        except Exception as exc:  # noqa: BLE001 — never let the stream die silently
            logger.exception("chat_stream: unexpected error")
            yield {"event": "error", "data": f"{type(exc).__name__}: {exc}"}
            return
        reply = final_messages[-1] if final_messages else AIMessage(content="")
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        for chunk in _CHUNK_RE.findall(content):
            yield {"event": "token", "data": chunk}
        logger.debug("chat_stream: emitting done event")
        yield {"event": "done", "data": ""}

    return EventSourceResponse(event_source())


@app.get("/tutor/chat/threads", response_model=list[ChatThreadSummary])
async def list_chat_threads(
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> list[ChatThreadSummary]:
    """Sidebar listing: one entry per chat thread the checkpointer knows
    about that belongs to the caller, newest first. Titled from the first
    user message."""
    user_id_var.set(str(current_user.id))
    owned_thread_ids = await chat_thread_store.list_thread_ids_for_user(current_user.id)

    thread_ids: list[str] = []
    seen: set[str] = set()
    async for checkpoint_tuple in chat_graph.checkpointer.alist(None):
        thread_id = checkpoint_tuple.config["configurable"]["thread_id"]
        if thread_id not in seen and thread_id in owned_thread_ids:
            seen.add(thread_id)
            thread_ids.append(thread_id)

    threads = []
    for thread_id in thread_ids:
        snapshot = await chat_graph.aget_state({"configurable": {"thread_id": thread_id}})
        messages = snapshot.values.get("messages", [])
        first_user_message = next((m for m in messages if isinstance(m, HumanMessage)), None)
        if first_user_message is None:
            continue
        title = _message_text(first_user_message)[:_THREAD_TITLE_MAX_LEN]
        threads.append(
            ChatThreadSummary(thread_id=thread_id, title=title, updated_at=snapshot.created_at)
        )
    threads.sort(key=lambda t: t.updated_at, reverse=True)
    return threads


@app.get("/tutor/chat/threads/{thread_id}", response_model=ChatThreadDetail)
async def get_chat_thread(
    thread_id: str,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> ChatThreadDetail:
    """Full message history for a thread, so the client can restore it and
    continue the conversation. 404s (not 403) for a thread the caller
    doesn't own, so ownership doesn't leak thread existence."""
    owner = await chat_thread_store.get_owner(thread_id)
    if owner is None or owner.user_id != current_user.id:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
    user_id_var.set(str(current_user.id))
    thread_id_var.set(thread_id)
    snapshot = await chat_graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = [
        ChatMessage(role="user" if isinstance(m, HumanMessage) else "assistant", content=text)
        for m in snapshot.values.get("messages", [])
        if isinstance(m, (HumanMessage, AIMessage)) and (text := _message_text(m))
    ]
    if not messages:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
    return ChatThreadDetail(thread_id=thread_id, messages=messages)


def _message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


async def _invoke(state: TutorState, *, user_id: int) -> dict:
    try:
        with propagate_attributes(user_id=str(user_id)):
            return await graph.ainvoke(state, config={"callbacks": _langfuse_callbacks()})
    except GatewayError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
