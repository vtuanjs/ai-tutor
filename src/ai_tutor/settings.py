"""Application settings loaded from environment / .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider API keys. Only providers with a key set are registered in the gateway.
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # Local Ollama server (docker compose up ollama). Needs no API key, so it
    # doubles as the free last-resort fallback and the no-keys dev setup.
    ollama_base_url: str = "http://localhost:11434"

    # Default model chain: first entry is the primary, the rest are fallbacks.
    # Format: "<provider>:<model>". Providers without an API key are skipped at runtime.
    default_model_chain: list[str] = Field(
        default=[
            "openai:gpt-4o-mini",
            "anthropic:claude-haiku-4-5",
            "google_genai:gemini-2.5-flash",
            "ollama:qwen3:0.6b",
        ]
    )

    # Circuit breaker tuning (per provider).
    circuit_failure_threshold: int = 5
    circuit_recovery_seconds: float = 30.0
    circuit_half_open_max_calls: int = 1

    # Retry tuning for transient errors within a single provider attempt.
    llm_max_retries: int = 2
    llm_retry_base_seconds: float = 0.5


@lru_cache
def get_settings() -> Settings:
    return Settings()
