"""Redis client for the gateway's chat-reply cache. Mirrors
`storages.rustfs.session`'s shape: a cached, cheap-to-hold long-lived client
(connection-pooled internally, unlike the S3 client, so it's safe to reuse
directly rather than opened fresh per call)."""

from functools import lru_cache

from redis.asyncio import Redis

from storages.redis.settings import get_redis_settings


@lru_cache
def get_redis_client() -> Redis:
    return Redis.from_url(get_redis_settings().url)
