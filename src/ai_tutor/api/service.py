"""Business logic behind the FastAPI routes in `api/app.py`.

Route functions in `app.py` are kept to Depends-wiring + a call into this
module — request validation, graph invocation, response shaping, and the SSE
event protocol all live here so they can be read/tested independently of
FastAPI's routing decorators.
"""

import json
import logging
import os
import re
from enum import StrEnum

from fastapi import HTTPException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from langgraph.graph.state import CompiledStateGraph

from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.graph import default_context
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_gateway import GatewayError, image_content_block
from ai_tutor.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatThreadDetail,
    ChatThreadSummary,
    QuestionRequest,
)
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput
from api import FILES_PATH_PREFIX
from middlewares import thread_id_var, user_id_var
from pkg.utils import uuid7
from storages import ChatThreadStore, ObjectStore, User

logger = logging.getLogger(__name__)


class SSEEventType(StrEnum):
    """The `chat_stream` SSE wire protocol's `event` values (see
    `stream_chat_events`'s docstring) — the frontend switches on these, so
    they're a fixed vocabulary."""

    THREAD = "thread"
    STATUS = "status"
    TOKEN = "token"
    DONE = "done"
    ERROR = "error"


# Splits a reply into word-sized, whitespace-preserving chunks for SSE
# streaming (the reply itself is generated in one shot, not token-by-token —
# see stream_chat_events's docstring).
_CHUNK_RE = re.compile(r"\S+\s*")

# Sidebar thread titles are derived from the first user message; keep them
# short enough to fit a single line in the list.
_THREAD_TITLE_MAX_LEN = 60


def object_key_from_path(path: str) -> str:
    if not path.startswith(FILES_PATH_PREFIX):
        raise HTTPException(status_code=400, detail=f"Invalid file path {path!r}")
    return path.removeprefix(FILES_PATH_PREFIX)


async def hydrate_image_url(image_path: str | None, object_store: ObjectStore) -> str | None:
    """Fetch an uploaded image and return it as a `data:` URI, for the
    checkpointer-free hint/solution flows only — safe to hydrate eagerly
    since that state is never persisted (unlike chat, see stream_chat_events)."""
    if not image_path:
        return None
    data, content_type = await object_store.get(object_key_from_path(image_path))
    return image_content_block(data, content_type)["image_url"]["url"]


def langfuse_callbacks() -> list:
    """Node/tool-call tracing for graph invocations, via Langfuse's LangChain
    callback handler. Only attached when Langfuse cloud creds are set
    (LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY/LANGFUSE_BASE_URL) — otherwise
    this is a no-op, same "keyless = free local dev" pattern as the model
    providers in ai_gateway.settings."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return []
    return [LangfuseCallbackHandler()]


def message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


async def invoke_graph(graph: CompiledStateGraph, state: TutorState, *, user_id: int) -> dict:
    try:
        with propagate_attributes(user_id=str(user_id)):
            return await graph.ainvoke(state, config={"callbacks": langfuse_callbacks()})
    except GatewayError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def get_hints(
    body: QuestionRequest,
    graph: CompiledStateGraph,
    current_user: User,
    object_store: ObjectStore,
) -> HintOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(
        routing_command=RoutingCommand.HINT,
        question=body.question,
        student_attempt=body.student_attempt,
        question_image_url=await hydrate_image_url(body.image_path, object_store),
    )
    result = await invoke_graph(graph, state, user_id=current_user.id)
    return result["hints"]


async def get_solution(
    body: QuestionRequest,
    graph: CompiledStateGraph,
    current_user: User,
    object_store: ObjectStore,
) -> SolutionOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(
        routing_command=RoutingCommand.SOLUTION,
        question=body.question,
        question_image_url=await hydrate_image_url(body.image_path, object_store),
    )
    result = await invoke_graph(graph, state, user_id=current_user.id)
    return result["solution"]


async def resolve_chat_thread_id(
    body: ChatRequest, current_user: User, chat_thread_store: ChatThreadStore
) -> str:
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
    return thread_id


async def build_chat_state_and_context(
    body: ChatRequest, object_store: ObjectStore
) -> tuple[TutorState, TutorContext]:
    message_content = body.message
    if body.image_path:
        # Persisted history only ever gets the path (a few dozen bytes) —
        # never the base64 bytes, which would bloat the checkpointer table
        # linearly with every image ever sent in this thread. The actual
        # image is hydrated below and passed via `context` (never
        # checkpointed) so TutorFlow can attach it for this call only.
        message_content = f"{body.message}\n\n![attached image]({body.image_path})"
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content=message_content)]
    )
    context = default_context(state)
    if body.image_path:
        data, content_type = await object_store.get(object_key_from_path(body.image_path))
        context = context.model_copy(
            update={"chat_image_block": image_content_block(data, content_type)}
        )
    return state, context


async def stream_chat_events(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    state: TutorState,
    context: TutorContext,
    current_user: User,
):
    """Stream a chat reply over SSE.

    Runs the full `chat` graph node (history, guardrails, memory, tool loop)
    keyed on `thread_id` — the client passes back the id from the first
    reply's "thread" event so follow-up turns see prior messages via the
    graph's checkpointer. The reply text itself is generated in one call
    then chunked for the client rather than streamed token-by-token, since
    the tool loop needs a complete response to decide whether to call a
    tool — but progress through that call (orchestrating, delegating to a
    sub-agent, calling a tool, answering) is streamed live as "status"
    events via the flow's `emit_status` (`ai_tutor.status`), which LangGraph
    carries out through the custom stream channel.
    """
    thread_id_var.set(thread_id)
    config = {"configurable": {"thread_id": thread_id}, "callbacks": langfuse_callbacks()}

    logger.debug("stream_chat_events: emitting thread event thread_id=%s", thread_id)
    yield {"event": SSEEventType.THREAD, "data": thread_id}
    final_messages: list[BaseMessage] | None = None
    try:
        # Group every trace for this thread (across turns) into one
        # Langfuse session, so a conversation reads as a single timeline
        # instead of one disconnected trace per turn.
        with propagate_attributes(session_id=thread_id, user_id=str(current_user.id)):
            async for mode, payload in chat_graph.astream(
                state, config, context=context, stream_mode=["custom", "updates"]
            ):
                if mode == "custom":
                    yield {"event": SSEEventType.STATUS, "data": json.dumps(payload)}
                else:
                    for node_update in payload.values():
                        if "messages" in node_update:
                            final_messages = node_update["messages"]
    except GatewayError as exc:
        logger.debug("stream_chat_events: emitting error event: %s", exc)
        yield {"event": SSEEventType.ERROR, "data": str(exc)}
        return
    except Exception as exc:  # noqa: BLE001 — never let the stream die silently
        logger.exception("stream_chat_events: unexpected error")
        yield {"event": SSEEventType.ERROR, "data": f"{type(exc).__name__}: {exc}"}
        return
    reply = final_messages[-1] if final_messages else AIMessage(content="")
    content = reply.content if isinstance(reply.content, str) else str(reply.content)
    for chunk in _CHUNK_RE.findall(content):
        yield {"event": SSEEventType.TOKEN, "data": chunk}
    logger.debug("stream_chat_events: emitting done event")
    yield {"event": SSEEventType.DONE, "data": ""}


async def list_chat_threads(
    chat_graph: CompiledStateGraph,
    current_user: User,
    chat_thread_store: ChatThreadStore,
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
        title = message_text(first_user_message)[:_THREAD_TITLE_MAX_LEN]
        threads.append(
            ChatThreadSummary(thread_id=thread_id, title=title, updated_at=snapshot.created_at)
        )
    threads.sort(key=lambda t: t.updated_at, reverse=True)
    return threads


async def get_chat_thread(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    current_user: User,
    chat_thread_store: ChatThreadStore,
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
        if isinstance(m, (HumanMessage, AIMessage)) and (text := message_text(m))
    ]
    if not messages:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
    return ChatThreadDetail(thread_id=thread_id, messages=messages)
