"""API-layer tests: gateway failures must be surfaced to the client, never
swallowed by an SSE stream closing silently or an unhandled 500; and the
chat UI's live status line must be driven by `status` SSE events emitted
mid-flow via `emit_status`."""

import httpx
import pytest
from langchain_core.messages import AIMessage

from ai_gateway import GatewayError
from ai_tutor.api import app as app_module
from ai_tutor.status import emit_status


async def _stream_chat_body(monkeypatch, fake_astream) -> str:
    monkeypatch.setattr(app_module.chat_graph, "astream", fake_astream)
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST", "/tutor/chat/stream", json={"message": "solve 2x^2 - 5x + 3 = 0"}
        ) as response:
            body = b""
            async for chunk in response.aiter_bytes():
                body += chunk
    return body.decode()


@pytest.mark.parametrize(
    "exc",
    [GatewayError("no tool-capable model in chain")],
)
async def test_chat_stream_emits_error_event_on_gateway_error(monkeypatch, exc):
    async def fake_astream(state, config, stream_mode):
        raise exc
        yield  # pragma: no cover — makes this an async generator

    text = await _stream_chat_body(monkeypatch, fake_astream)
    assert "event: error" in text
    assert str(exc) in text
    assert "event: done" not in text


async def test_chat_stream_emits_status_events_from_the_flow(monkeypatch):
    """The custom stream channel carries `emit_status` payloads out as SSE
    `status` events, in the order the flow emits them; the final reply then
    arrives as `token` events."""

    async def fake_astream(state, config, stream_mode):
        yield ("custom", {"status": "thinking"})
        yield ("custom", {"status": "delegating", "agent": "math_tools_agent"})
        yield ("custom", {"status": "calling_tool", "tool": "calculate"})
        yield ("custom", {"status": "answering"})
        yield ("updates", {"chat": {"messages": [AIMessage(content="x = 1 or x = 1.5")]}})

    text = await _stream_chat_body(monkeypatch, fake_astream)
    assert 'event: status\r\ndata: {"status": "thinking"}' in text
    assert '"status": "delegating", "agent": "math_tools_agent"' in text
    assert '"status": "calling_tool", "tool": "calculate"' in text
    assert '"status": "answering"' in text
    # The reply is chunked word-by-word into token events, so assert on a
    # distinctive chunk rather than the whole string.
    assert "event: token" in text
    assert "1.5" in text
    assert "event: done" in text


def test_emit_status_is_a_no_op_outside_a_graph_run():
    # No graph run / stream writer in context — must not raise.
    emit_status("thinking")
    emit_status("calling_tool", tool="calculate")


async def test_hints_returns_503_on_gateway_error(monkeypatch):
    async def fake_ainvoke(state):
        raise GatewayError("no model in chain has credentials configured")

    monkeypatch.setattr(app_module.graph, "ainvoke", fake_ainvoke)

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/tutor/hints", json={"question": "solve 2x^2 - 5x + 3 = 0"})

    assert response.status_code == 503
