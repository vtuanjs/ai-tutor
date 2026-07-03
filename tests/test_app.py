"""API-layer tests: gateway failures must be surfaced to the client, never
swallowed by an SSE stream closing silently or an unhandled 500."""

import httpx
import pytest

from ai_gateway import GatewayError
from ai_tutor.api import app as app_module


@pytest.mark.parametrize(
    "exc",
    [GatewayError("no tool-capable model in chain")],
)
async def test_chat_stream_emits_error_event_on_gateway_error(monkeypatch, exc):
    async def fake_ainvoke(state, config):
        raise exc

    monkeypatch.setattr(app_module.chat_graph, "ainvoke", fake_ainvoke)

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST", "/tutor/chat/stream", json={"message": "solve 2x^2 - 5x + 3 = 0"}
        ) as response:
            body = b""
            async for chunk in response.aiter_bytes():
                body += chunk

    text = body.decode()
    assert "event: error" in text
    assert str(exc) in text
    assert "event: done" not in text


async def test_hints_returns_503_on_gateway_error(monkeypatch):
    async def fake_ainvoke(state):
        raise GatewayError("no model in chain has credentials configured")

    monkeypatch.setattr(app_module.graph, "ainvoke", fake_ainvoke)

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/tutor/hints", json={"question": "solve 2x^2 - 5x + 3 = 0"})

    assert response.status_code == 503
