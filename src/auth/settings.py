"""Token-signing policy. Where the account data itself lives is
`storages.postgres.settings.StorageSettings` — kept separate so this package stays
usable (and extractable, like `ai_gateway`) independent of storage choice.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # HMAC secret for signing access tokens. This default is dev-only and
    # publicly known (it's in this file) — always override via
    # JWT_SECRET_KEY in any environment beyond a laptop.
    jwt_secret_key: str = "dev-only-insecure-secret-override-in-.env"
    jwt_algorithm: str = "HS256"

    # No refresh-token flow for v1 — a single access token, long-lived
    # enough that a student isn't logged out mid-session. Configurable via
    # env: JWT_ACCESS_TOKEN_EXPIRE_MINUTES.
    jwt_access_token_expire_minutes: int = 60 * 24


@lru_cache
def get_auth_settings() -> AuthSettings:
    return AuthSettings()
