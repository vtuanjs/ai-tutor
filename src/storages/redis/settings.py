"""Redis connection settings for the gateway's chat-reply cache. Separate
from `storages.postgres.settings`/`storages.rustfs.settings` since this
backend is configured independently — see `storages.redis`."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="REDIS_",
        extra="ignore",
    )

    # Empty = the cache backend is disabled (storages.providers.get_chat_cache_store
    # returns None, ai_gateway falls back to NullCache) — same keyless-is-free
    # pattern as the provider API keys. Set to use the docker-compose Redis
    # started by `just up`: redis://localhost:6380/0
    url: str = ""
    # How long a cached reply stays valid before it's treated as a miss again.
    chat_cache_ttl_seconds: int = 86400


@lru_cache
def get_redis_settings() -> RedisSettings:
    return RedisSettings()
