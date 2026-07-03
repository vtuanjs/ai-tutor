"""Small, dependency-free helpers shared across packages in this repo."""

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
