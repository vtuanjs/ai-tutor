"""Auth endpoint tests: register/login/me against an in-memory DB (see
conftest.py) — no real Postgres, no network."""


async def test_register_returns_public_user(client):
    response = await client.post(
        "/auth/register", json={"email": "new@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["email"] == "new@example.com"
    assert "id" in body
    assert "hashed_password" not in body


async def test_register_duplicate_email_is_rejected(client):
    payload = {"email": "dup@example.com", "password": "password123"}
    first = await client.post("/auth/register", json=payload)
    second = await client.post("/auth/register", json=payload)
    assert first.status_code == 200
    assert second.status_code == 409


async def test_login_wrong_password_is_rejected(client):
    await client.post(
        "/auth/register", json={"email": "wrong@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "wrong@example.com", "password": "not-the-password"}
    )
    assert response.status_code == 401


async def test_login_correct_credentials_returns_a_token(client):
    await client.post(
        "/auth/register", json={"email": "right@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "right@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]


async def test_me_requires_a_token(client):
    response = await client.get("/auth/me")
    assert response.status_code == 401


async def test_me_returns_the_authenticated_user(client, auth_headers):
    response = await client.get("/auth/me", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["email"] == "student@example.com"
