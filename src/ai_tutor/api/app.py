"""Custom FastAPI surface in front of the ai_tutor graph.

Registered in langgraph.json under "http.app", so `langgraph dev` serves it
alongside the standard LangGraph run/stream API. Endpoints invoke the graph
directly (stateless per request); for thread-persistent state use the
LangGraph API itself, which adds checkpointing.
"""

import re
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ai_tutor.agents.ai_tutor.graph import chat_graph, graph
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_gateway import AllProvidersFailedError, get_gateway
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

# Splits a reply into word-sized, whitespace-preserving chunks for SSE
# streaming (the reply itself is generated in one shot, not token-by-token —
# see chat_stream's docstring).
_CHUNK_RE = re.compile(r"\S+\s*")

app = FastAPI(title="AI Tutor", version="0.1.0")

_WEB_DIR = Path(__file__).resolve().parents[3] / "web"
if _WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=_WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_WEB_DIR / "index.html")


class QuestionRequest(BaseModel):
    question: str
    student_attempt: str | None = None


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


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
        except AllProvidersFailedError as exc:
            yield {"event": "error", "data": str(exc)}
            return
        reply = result["messages"][-1]
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        for chunk in _CHUNK_RE.findall(content):
            yield {"event": "token", "data": chunk}
        yield {"event": "done", "data": ""}

    return EventSourceResponse(event_source())


async def _invoke(state: TutorState) -> dict:
    try:
        return await graph.ainvoke(state)
    except AllProvidersFailedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
