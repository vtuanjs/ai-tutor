"""Custom FastAPI surface in front of the ai_tutor graph.

Registered in langgraph.json under "http.app", so `langgraph dev` serves it
alongside the standard LangGraph run/stream API. Endpoints invoke the graph
directly (stateless per request); for thread-persistent state use the
LangGraph API itself, which adds checkpointing.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ai_tutor.agents.ai_tutor.graph import graph
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState
from ai_tutor.gateway import AllProvidersFailedError, get_gateway
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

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
    """Stream a single-turn chat reply token-by-token over SSE."""
    gateway = get_gateway()

    async def event_source():
        try:
            async for token in gateway.stream([HumanMessage(content=body.message)]):
                yield {"event": "token", "data": token}
            yield {"event": "done", "data": ""}
        except AllProvidersFailedError as exc:
            yield {"event": "error", "data": str(exc)}

    return EventSourceResponse(event_source())


async def _invoke(state: TutorState) -> dict:
    try:
        return await graph.ainvoke(state)
    except AllProvidersFailedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
