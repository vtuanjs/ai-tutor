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
    alibaba_api_key: str = ""
    anyapi_api_key: str = ""
    groq_api_key: str = ""

    # Optional OpenAI-compatible base URL. Set it to route the "openai" provider
    # through a gateway such as OpenRouter (https://openrouter.ai/api/v1) or a
    # self-hosted proxy instead of api.openai.com. Empty = OpenAI's own endpoint.
    # When using OpenRouter, the model ids must be its vendor slugs (openai/gpt-4o).
    openai_base_url: str = Field(default="", validation_alias="OPENAI_API_URL")

    # Alibaba DashScope's OpenAI-compatible endpoint (Qwen models). Unlike
    # openai_base_url this is a separate provider (own credentials, own
    # circuit breaker) that happens to speak the same wire format — see
    # Provider.ALIBABA and AIGateway._client.
    alibaba_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        validation_alias="ALIBABA_OPENAI_API_URL",
    )

    # AnyAPI (https://anyapi.ai) — a unified OpenAI-wire-format gateway to
    # 400+ models (OpenAI, Anthropic, Google, ...) behind one key. Separate
    # provider from openai_base_url (own credentials, own circuit breaker),
    # same shape as Provider.ALIBABA — see Provider.ANYAPI and
    # client_factory.build_chat_model.
    anyapi_base_url: str = Field(
        default="https://api.anyapi.ai/v1",
        validation_alias="ANYAPI_API_URL",
    )

    # Groq (https://console.groq.com) — a fast open-weight-model host (Llama,
    # GPT-OSS, ...) that speaks the OpenAI-compatible wire format. Separate
    # provider from openai_base_url (own credentials, own circuit breaker),
    # same shape as Provider.ALIBABA/Provider.ANYAPI — see Provider.GROQ and
    # client_factory.build_chat_model.
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias="GROQ_API_URL",
    )

    # Local Ollama server. Needs no API key, so it doubles as the free
    # last-resort fallback and the no-keys dev setup. Empty = let the Ollama
    # client fall back to its own default (http://localhost:11434); only set
    # when pointing at a non-default host.
    ollama_base_url: str = Field(default="", validation_alias="OLLAMA_BASE_URL")

    # Default model chain: used for any task with no tier/task chain of its
    # own (see TutorSettings.model_chain_for) — i.e. tasks not yet given a
    # deliberate local routing. Cloud-first on purpose: an uncategorized task
    # gets the strongest available default rather than silently landing on
    # the small local model. Format: "<provider>:<model>"; providers without
    # an API key are skipped at runtime.
    default_model_chain: list[str] = Field(
        default_factory=lambda: [
            Provider.OPENAI.model_id(Model.GPT_4O_MINI),
            Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_HAIKU_4_5),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN_PLUS),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
            Provider.OLLAMA.model_id(Model.QWEN3_4B),
        ]
    )

    # Each model tier owns its own fallback chain, from cheapest (LIGHT) to
    # strongest (HEAVY). OpenAI-first: every known task (see
    # TutorSettings.task_weights) tries the OpenAI (via OpenRouter) model
    # first, then Anthropic/Google models via AnyAPI (no native
    # ANTHROPIC_API_KEY/GOOGLE_API_KEY configured); the free AnyAPI vision
    # model is the last-resort fallback for image-bearing calls (Ollama's
    # qwen3:4b is text-only), with local Ollama as the final free fallback for
    # everything else. Configurable via env, e.g.
    # TIER_MODEL_CHAINS='{"heavy": ["openai:openai/gpt-4o"]}'.
    tier_model_chains: dict[ModelTier, list[str]] = Field(
        default_factory=lambda: {
            ModelTier.LIGHT: [
                Provider.OPENAI.model_id(Model.GPT_4O_MINI),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_HAIKU_4_5),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
                Provider.ALIBABA.model_id(Model.QWEN_TURBO),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
                Provider.GROQ.model_id(Model.GROQ_LLAMA_3_1_8B),
                Provider.OLLAMA.model_id(Model.QWEN3_4B),
            ],
            ModelTier.STANDARD: [
                Provider.OPENAI.model_id(Model.GPT_4O_MINI),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_HAIKU_4_5),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
                Provider.ALIBABA.model_id(Model.QWEN_PLUS),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
                Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
                Provider.OLLAMA.model_id(Model.QWEN3_4B),
            ],
            ModelTier.HEAVY: [
                Provider.OPENAI.model_id(Model.GPT_4O),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
                Provider.ALIBABA.model_id(Model.QWEN_MAX),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
                Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
                Provider.OLLAMA.model_id(Model.QWEN3_4B),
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

    # Root log level across the gateway/flows/API layers (e.g. DEBUG, INFO,
    # WARNING). Noisy third-party loggers (httpcore, watchfiles, ...) are
    # always capped at WARNING regardless of this setting.
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
