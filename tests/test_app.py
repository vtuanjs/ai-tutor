"""API-layer tests: gateway failures must be surfaced to the client, never
swallowed by an SSE stream closing silently or an unhandled 500; the chat
UI's live status line must be driven by `status` SSE events emitted mid-flow
via `emit_status`; and chat threads must stay scoped to the user that
created them."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from ai_gateway import GatewayError
from ai_tutor.api import app as app_module
from ai_tutor.status import emit_status


async def _stream_chat_body(client, auth_headers, monkeypatch, fake_astream) -> str:
    monkeypatch.setattr(app_module.chat_graph, "astream", fake_astream)
    async with client.stream(
        "POST",
        "/tutor/chat/stream",
        json={"message": "solve 2x^2 - 5x + 3 = 0"},
        headers=auth_headers,
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    return body.decode()


@pytest.mark.parametrize(
    "exc",
    [GatewayError("no tool-capable model in chain")],
)
async def test_chat_stream_emits_error_event_on_gateway_error(
    client, auth_headers, monkeypatch, exc
):
    async def fake_astream(state, config, stream_mode):
        raise exc
        yield  # pragma: no cover — makes this an async generator

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert "event: error" in text
    assert str(exc) in text
    assert "event: done" not in text


async def test_chat_stream_requires_authentication(client):
    async with client.stream(
        "POST", "/tutor/chat/stream", json={"message": "solve 2x^2 - 5x + 3 = 0"}
    ) as response:
        assert response.status_code == 401


async def test_chat_stream_emits_status_events_from_the_flow(client, auth_headers, monkeypatch):
    """The custom stream channel carries `emit_status` payloads out as SSE
    `status` events, in the order the flow emits them; the final reply then
    arrives as `token` events."""

    async def fake_astream(state, config, stream_mode):
        yield ("custom", {"status": "thinking"})
        yield ("custom", {"status": "delegating", "agent": "math_tools_agent"})
        yield ("custom", {"status": "calling_tool", "tool": "calculate"})
        yield ("custom", {"status": "answering"})
        yield ("updates", {"chat": {"messages": [AIMessage(content="x = 1 or x = 1.5")]}})

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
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


async def test_hints_returns_503_on_gateway_error(client, auth_headers, monkeypatch):
    async def fake_ainvoke(state, config=None):
        raise GatewayError("no model in chain has credentials configured")

    monkeypatch.setattr(app_module.graph, "ainvoke", fake_ainvoke)

    response = await client.post(
        "/tutor/hints",
        json={"question": "solve 2x^2 - 5x + 3 = 0"},
        headers=auth_headers,
    )

    assert response.status_code == 503


async def test_hints_requires_authentication(client):
    response = await client.post("/tutor/hints", json={"question": "solve 2x^2 - 5x + 3 = 0"})
    assert response.status_code == 401


async def test_lifespan_swaps_chat_graph_to_a_postgres_checkpointer(monkeypatch):
    """`chat_graph` starts life on an in-memory checkpointer (so the module
    stays importable with no live Postgres — see the ASGITransport-based
    `client` fixture, which never runs `lifespan`); a real server run must
    swap it for a Postgres-backed one so history survives restarts."""
    calls = []

    class FakePool:
        def __init__(self, **kwargs):
            calls.append(("pool_init", kwargs))

        async def open(self):
            calls.append(("pool_open",))

        async def close(self):
            calls.append(("pool_close",))

    class FakeSaver(InMemorySaver):
        """Subclasses a real `BaseCheckpointSaver` — `StateGraph.compile`
        rejects a duck-typed stand-in (`ensure_valid_checkpointer` does an
        `isinstance` check) — and adds the `setup()` `AsyncPostgresSaver`
        has but `InMemorySaver` doesn't, so `lifespan` can call it."""

        def __init__(self, pool):
            super().__init__()
            calls.append(("saver_init", pool))

        async def setup(self):
            calls.append(("saver_setup",))

    monkeypatch.setattr(app_module, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(app_module, "AsyncPostgresSaver", FakeSaver)
    original_chat_graph = app_module.chat_graph

    async with app_module.lifespan(app_module.app):
        assert isinstance(app_module.chat_graph.checkpointer, FakeSaver)
        assert app_module.chat_graph is not original_chat_graph

    assert [c[0] for c in calls] == [
        "pool_init",
        "pool_open",
        "saver_init",
        "saver_setup",
        "pool_close",
    ]


async def _register_and_login(client, email: str) -> dict:
    await client.post("/auth/register", json={"email": email, "password": "password123"})
    response = await client.post("/auth/login", json={"email": email, "password": "password123"})
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


async def test_a_user_cannot_read_another_users_chat_thread(client, monkeypatch):
    owner_headers = await _register_and_login(client, "owner@example.com")
    other_headers = await _register_and_login(client, "other@example.com")

    async def fake_astream(state, config, stream_mode):
        yield ("updates", {"chat": {"messages": [AIMessage(content="the answer is 42")]}})

    class FakeSnapshot:
        values = {"messages": [AIMessage(content="the answer is 42")]}

    async def fake_aget_state(config):
        return FakeSnapshot()

    monkeypatch.setattr(app_module.chat_graph, "astream", fake_astream)
    monkeypatch.setattr(app_module.chat_graph, "aget_state", fake_aget_state)
    async with client.stream(
        "POST", "/tutor/chat/stream", json={"message": "hi"}, headers=owner_headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    thread_id = thread_line.removeprefix("data:").strip()

    owner_response = await client.get(f"/tutor/chat/threads/{thread_id}", headers=owner_headers)
    other_response = await client.get(f"/tutor/chat/threads/{thread_id}", headers=other_headers)

    assert owner_response.status_code == 200
    assert other_response.status_code == 404
