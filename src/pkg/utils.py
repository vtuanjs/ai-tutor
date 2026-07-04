"""Small, dependency-free helpers shared across packages in this repo."""

import os
import time
import uuid

# Exception class names treated as transient (worth retrying on the same
# provider). Matched by name so we don't import every provider SDK here.
_TRANSIENT_ERROR_NAMES = {
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OverloadedError",
    "Timeout",
    "TimeoutError",
    "ConnectionError",
}


def is_transient(exc: Exception) -> bool:
    return type(exc).__name__ in _TRANSIENT_ERROR_NAMES


def parse_model_id(model_id: str) -> tuple[str, str]:
    provider, sep, model = model_id.partition(":")
    if not sep or not model:
        raise ValueError(f"Invalid model id {model_id!r}; expected '<provider>:<model>'")
    return provider, model


def exponential_backoff_delay(base_seconds: float, attempt: int) -> float:
    return base_seconds * (2**attempt)


def uuid7() -> str:
    """RFC 9562 UUID version 7, as a 32-character hex string (no dashes,
    matching `uuid.uuid4().hex`'s shape). A 48-bit millisecond timestamp
    prefix makes ids generated in order sort the same as their generation
    order, unlike uuid4's fully-random layout — useful for request/thread
    ids where insertion order should line up with id order."""
    unix_ts_ms = int(time.time() * 1000)
    rand = os.urandom(10)

    ts_bytes = unix_ts_ms.to_bytes(6, "big")
    # Byte 6: high nibble is the version (0111), low nibble is random.
    # Byte 8: high 2 bits are the variant (10), remaining 6 bits are random.
    byte6 = 0x70 | (rand[0] & 0x0F)
    byte8 = 0x80 | (rand[2] & 0x3F)
    uuid_bytes = ts_bytes + bytes([byte6, rand[1], byte8]) + rand[3:10]
    return uuid.UUID(bytes=uuid_bytes).hex
