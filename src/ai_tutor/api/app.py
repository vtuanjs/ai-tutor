"""Custom FastAPI surface in front of the ai_tutor graph.

Registered in langgraph.json under "http.app", so `langgraph dev` serves it
alongside the standard LangGraph run/stream API. The hints/solution endpoints
invoke `graph` directly (stateless per request). The chat endpoints use
`chat_graph`, a separate compilation with an in-memory checkpointer, so a
`thread_id` threads conversation history across calls and the sidebar can
list/restore threads.
"""

import os
import re
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ai_tutor.agents.ai_tutor.graph import chat_graph, graph
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_gateway import GatewayError, get_gateway
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

# Splits a reply into word-sized, whitespace-preserving chunks for SSE
# streaming (the reply itself is generated in one shot, not token-by-token —
# see chat_stream's docstring).
_CHUNK_RE = re.compile(r"\S+\s*")

# Sidebar thread titles are derived from the first user message; keep them
# short enough to fit a single line in the list.
_THREAD_TITLE_MAX_LEN = 60

app = FastAPI(title="AI Tutor", version="0.1.0")

_WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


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
async def hints(body: QuestionRequest) -> HintOutput:
    state = TutorState(
        routing_command=RoutingCommand.HINT,
        question=body.question,
        student_attempt=body.student_attempt,
    )
    result = await _invoke(state)
    return result["hints"]


@app.post("/tutor/solution", response_model=SolutionOutput)
async def solution(body: QuestionRequest) -> SolutionOutput:
    state = TutorState(routing_command=RoutingCommand.SOLUTION, question=body.question)
    result = await _invoke(state)
    return result["solution"]


@app.post("/tutor/chat/stream")
async def chat_stream(body: ChatRequest) -> EventSourceResponse:
    """Stream a chat reply over SSE.

    Runs the full `chat` graph node (history, guardrails, memory, tool loop)
    keyed on `thread_id` — the client passes back the id from the first
    reply's "thread" event so follow-up turns see prior messages via the
    graph's checkpointer. The reply is generated in one call, then chunked
    for the client rather than streamed token-by-token, since the tool loop
    needs a complete response to decide whether to call a tool.
    """
    thread_id = body.thread_id or uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content=body.message)]
    )

    async def event_source():
        yield {"event": "thread", "data": thread_id}
        try:
            result = await chat_graph.ainvoke(state, config)
        except GatewayError as exc:
            yield {"event": "error", "data": str(exc)}
            return
        reply = result["messages"][-1]
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        for chunk in _CHUNK_RE.findall(content):
            yield {"event": "token", "data": chunk}
        yield {"event": "done", "data": ""}

    return EventSourceResponse(event_source())


@app.get("/tutor/chat/threads", response_model=list[ChatThreadSummary])
async def list_chat_threads() -> list[ChatThreadSummary]:
    """Sidebar listing: one entry per chat thread the checkpointer knows
    about, newest first. Titled from the first user message."""
    thread_ids: list[str] = []
    seen: set[str] = set()
    async for checkpoint_tuple in chat_graph.checkpointer.alist(None):
        thread_id = checkpoint_tuple.config["configurable"]["thread_id"]
        if thread_id not in seen:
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
async def get_chat_thread(thread_id: str) -> ChatThreadDetail:
    """Full message history for a thread, so the client can restore it and
    continue the conversation."""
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


async def _invoke(state: TutorState) -> dict:
    try:
        return await graph.ainvoke(state)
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
# and shadow them, breaking Studio. `langgraph dev` sets this env var.
_RUNNING_UNDER_LANGGRAPH_DEV = os.environ.get("LANGSMITH_LANGGRAPH_API_VARIANT") == "local_dev"
if _WEB_DIST.is_dir() and not _RUNNING_UNDER_LANGGRAPH_DEV:
    app.mount("/", StaticFiles(directory=_WEB_DIST, html=True), name="web")
