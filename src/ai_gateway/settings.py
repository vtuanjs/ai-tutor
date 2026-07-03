"""Application settings loaded from environment / .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.model_tier import ModelTier
from ai_gateway.models import Model
from ai_gateway.providers import Provider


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
        default_factory=lambda: [
            Provider.OPENAI.model_id(Model.GPT_4O_MINI),
            Provider.ANTHROPIC.model_id(Model.CLAUDE_HAIKU_4_5),
            Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_FLASH),
            Provider.OLLAMA.model_id(Model.QWEN3_0_6B),
        ]
    )

    # Each model tier owns its own fallback chain, from cheapest/local (LIGHT)
    # to strongest (HEAVY). STANDARD mirrors default_model_chain out of the
    # box. Configurable via env, e.g.
    # TIER_MODEL_CHAINS='{"heavy": ["openai:gpt-4o"]}'.
    tier_model_chains: dict[ModelTier, list[str]] = Field(
        default_factory=lambda: {
            ModelTier.LIGHT: [Provider.OLLAMA.model_id(Model.QWEN3_0_6B)],
            ModelTier.STANDARD: [
                Provider.OPENAI.model_id(Model.GPT_4O_MINI),
                Provider.ANTHROPIC.model_id(Model.CLAUDE_HAIKU_4_5),
                Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_FLASH),
                Provider.OLLAMA.model_id(Model.QWEN3_0_6B),
            ],
            ModelTier.HEAVY: [
                Provider.OPENAI.model_id(Model.GPT_4O),
                Provider.ANTHROPIC.model_id(Model.CLAUDE_SONNET_4_5),
                Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_PRO),
                Provider.OLLAMA.model_id(Model.QWEN3_0_6B),
            ],
        }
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
