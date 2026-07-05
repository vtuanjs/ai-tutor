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
    async def fake_astream(state, config, context=None, stream_mode=None):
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

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("custom", {"status": "orchestrating"})
        yield ("custom", {"status": "delegating", "agent": "math_tools_agent"})
        yield ("custom", {"status": "calling_tool", "tool": "calculate"})
        yield ("custom", {"status": "answering"})
        yield ("updates", {"chat": {"messages": [AIMessage(content="x = 1 or x = 1.5")]}})

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert 'event: status\r\ndata: {"status": "orchestrating"}' in text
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
    emit_status("orchestrating")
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

    async def fake_ensure_bucket():
        calls.append(("ensure_bucket",))

    monkeypatch.setattr(app_module, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(app_module, "AsyncPostgresSaver", FakeSaver)
    monkeypatch.setattr(app_module, "ensure_bucket", fake_ensure_bucket)
    original_chat_graph = app_module.chat_graph

    async with app_module.lifespan(app_module.app):
        assert isinstance(app_module.chat_graph.checkpointer, FakeSaver)
        assert app_module.chat_graph is not original_chat_graph

    assert [c[0] for c in calls] == [
        "ensure_bucket",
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

    async def fake_astream(state, config, context=None, stream_mode=None):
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


async def test_upload_file_round_trip(client, auth_headers):
    response = await client.post(
        "/tutor/files",
        files={"file": ("q.png", b"fake png bytes", "image/png")},
        headers=auth_headers,
    )
    assert response.status_code == 200
    path = response.json()["path"]
    assert path.startswith("/tutor/files/")

    get_response = await client.get(path, headers=auth_headers)
    assert get_response.status_code == 200
    assert get_response.content == b"fake png bytes"
    assert get_response.headers["content-type"] == "image/png"


async def test_upload_file_rejects_unsupported_content_type(client, auth_headers):
    response = await client.post(
        "/tutor/files",
        files={"file": ("q.txt", b"not an image", "text/plain")},
        headers=auth_headers,
    )
    assert response.status_code == 415


async def test_get_file_404s_for_a_key_uploaded_by_another_user(client):
    owner_headers = await _register_and_login(client, "file-owner@example.com")
    other_headers = await _register_and_login(client, "file-other@example.com")

    upload = await client.post(
        "/tutor/files",
        files={"file": ("q.png", b"bytes", "image/png")},
        headers=owner_headers,
    )
    path = upload.json()["path"]

    owner_get = await client.get(path, headers=owner_headers)
    other_get = await client.get(path, headers=other_headers)

    assert owner_get.status_code == 200
    assert other_get.status_code == 404


async def test_chat_stream_persists_image_path_not_base64(client, auth_headers, monkeypatch):
    """The checkpointed message must carry the markdown-embedded path, never
    the uploaded bytes — that's what keeps the checkpointer table small."""
    upload = await client.post(
        "/tutor/files",
        files={"file": ("q.png", b"fake png bytes", "image/png")},
        headers=auth_headers,
    )
    path = upload.json()["path"]

    captured_state = {}

    async def fake_astream(state, config, context=None, stream_mode=None):
        captured_state["state"] = state
        captured_state["context"] = context
        yield ("updates", {"chat": {"messages": [AIMessage(content="I see a picture")]}})

    monkeypatch.setattr(app_module.chat_graph, "astream", fake_astream)
    async with client.stream(
        "POST",
        "/tutor/chat/stream",
        json={"message": "what is this?", "image_path": path},
        headers=auth_headers,
    ) as response:
        async for _ in response.aiter_bytes():
            pass

    persisted_content = captured_state["state"].messages[0].content
    assert persisted_content == f"what is this?\n\n![attached image]({path})"
    assert "fake png bytes".encode().hex() not in persisted_content
    assert captured_state["context"].chat_image_block == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,ZmFrZSBwbmcgYnl0ZXM="},
    }


async def test_hints_hydrates_image_path_into_a_data_url(client, auth_headers, monkeypatch):
    upload = await client.post(
        "/tutor/files",
        files={"file": ("q.png", b"fake png bytes", "image/png")},
        headers=auth_headers,
    )
    path = upload.json()["path"]

    captured_state = {}

    async def fake_ainvoke(state, config=None):
        captured_state["state"] = state
        return {"hints": type("Hints", (), {"hints": ["hint 1"]})()}

    monkeypatch.setattr(app_module.graph, "ainvoke", fake_ainvoke)
    response = await client.post(
        "/tutor/hints",
        json={"question": "solve for x", "image_path": path},
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert (
        captured_state["state"].question_image_url == "data:image/png;base64,ZmFrZSBwbmcgYnl0ZXM="
    )
