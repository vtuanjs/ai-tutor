"""Application settings loaded from environment / .env file."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.model_tier import ModelTier
from ai_gateway.models import Model
from ai_gateway.providers import Provider

# Ollama Cloud's own host — the default ollama_base_url below, and also the
# marker client_factory.has_credentials uses to tell "cloud" (needs
# OLLAMA_API_KEY) apart from "self-hosted" (needs nothing) Ollama.
OLLAMA_CLOUD_BASE_URL = "https://ollama.com"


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
    github_model_key: str = Field(default="", validation_alias="GITHUB_MODEL_KEY")
    hyperbolic_api_key: str = Field(default="", validation_alias="HYPERBOLIC_API_KEY")

    # Optional override of OpenAI's own endpoint (api.openai.com) — e.g. a
    # corporate proxy in front of it. Leave unset for the default. Not used to
    # reach OpenRouter — that's Provider.OPENROUTER below, its own provider
    # with its own credentials/circuit breaker, since it's a distinct account
    # with its own rate limits/credit balance, not just an alternate endpoint
    # for the same OpenAI account.
    openai_base_url: str = Field(default="", validation_alias="OPENAI_API_URL")

    # OpenRouter (https://openrouter.ai) — a unified OpenAI-wire-format gateway
    # to OpenAI/Anthropic/Google/etc. models behind one key, using OpenRouter's
    # own vendor-slug model ids (openai/gpt-4o, openai/gpt-4o-mini, ...).
    # Separate provider from Provider.OPENAI (own credentials, own circuit
    # breaker) that happens to speak the same wire format — same shape as
    # Provider.ALIBABA/ANYAPI/GROQ — see client_factory.build_chat_model.
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias="OPENROUTER_API_URL",
    )
    openrouter_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")

    # Per-model-id (full "<provider>:<model>" string, not just Model) output
    # ceiling override, applied ahead of MODEL_MAX_COMPLETION_TOKENS in
    # models.py, and — unlike that shared ceiling — enforced even when a
    # caller leaves max_tokens unset (see model_selection.clamp_max_tokens).
    # Exists for cases the shared Model-keyed ceiling can't express: this
    # project's default OpenRouter account's free/low-tier credits can only
    # afford a few thousand output tokens per gpt-4o(-mini) call — far below
    # the model's own 16,384-token published ceiling — so an uncapped request
    # 402s instead of the provider serving a smaller completion. Defaulted
    # here (not just left to .env) so `just eval` and friends work out of the
    # box; override via env if the account backing OPENROUTER_API_KEY
    # changes, e.g. MODEL_MAX_TOKENS_OVERRIDES='{"openrouter:openai/gpt-4o": 16384}'.
    model_max_tokens_overrides: dict[str, int] = Field(
        default_factory=lambda: {
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI): 3_000,
            Provider.OPENROUTER.model_id(Model.GPT_4O): 3_000,
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE): 3_000,
        }
    )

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

    # GitHub Models (https://github.com/marketplace/models) — a free-tier,
    # rate-limited catalog of OpenAI/Meta/Microsoft/etc. models, authenticated
    # with a GitHub PAT and speaking the OpenAI-compatible wire format.
    # Separate provider from openai_base_url (own credentials, own circuit
    # breaker), same shape as Provider.ALIBABA/ANYAPI/GROQ — see
    # Provider.GITHUB and client_factory.build_chat_model. Model ids reuse the
    # same "openai/gpt-4o-mini"/"openai/gpt-4o" slugs as Provider.OPENROUTER
    # (GitHub Models' catalog uses the same "publisher/model-name" format).
    github_base_url: str = Field(
        default="https://models.github.ai/inference",
        validation_alias="GITHUB_MODELS_API_URL",
    )

    # Hyperbolic (https://hyperbolic.ai) — a GPU-cloud host serving open-weight
    # models (Llama, DeepSeek, Qwen, ...) at low cost, OpenAI-compatible wire
    # format. Separate provider from openai_base_url (own credentials, own
    # circuit breaker), same shape as Provider.ALIBABA/ANYAPI/GROQ/GITHUB —
    # see Provider.HYPERBOLIC and client_factory.build_chat_model.
    hyperbolic_base_url: str = Field(
        default="https://api.hyperbolic.xyz/v1",
        validation_alias="HYPERBOLIC_API_URL",
    )

    # Ollama Cloud (https://ollama.com) — the free/paid hosted last-resort
    # fallback (see Ollama Cloud pricing: a free tier exists, rate-limited).
    # Requires OLLAMA_API_KEY below; client_factory.build_chat_model sends it
    # as an `Authorization: Bearer` header (langchain_ollama/the ollama SDK
    # take no `api_key` constructor kwarg, unlike the other providers here).
    # Overriding OLLAMA_API_URL to point at a self-hosted server instead needs
    # no key at all — see client_factory.has_credentials.
    ollama_base_url: str = Field(default=OLLAMA_CLOUD_BASE_URL, validation_alias="OLLAMA_API_URL")
    ollama_api_key: str = Field(default="", validation_alias="OLLAMA_API_KEY")

    # Default model chain: used for any task with no tier/task chain of its
    # own (see TutorSettings.model_chain_for) — i.e. tasks not yet given a
    # deliberate local routing. Left empty by default: the `_default_to_standard`
    # validator below aliases it to the STANDARD tier chain when unset, so an
    # uncategorized task lands on the workhorse quality floor and the two never
    # drift out of sync. Set it explicitly (env DEFAULT_MODEL_CHAIN) to override
    # with a bespoke chain; format "<provider>:<model>", providers without an
    # API key are skipped at runtime.
    default_model_chain: list[str] = Field(default_factory=list)

    # Each model tier owns its own fallback chain, differentiated by a real
    # cost/strength FLOOR — the tiers used to be nearly identical, which
    # defeated the point of routing tasks by weight. The dividing line is what
    # a chain is *allowed to fall to*, not just its primary. Each tier is tuned
    # for its actual consumer (the task(s) that still resolve to it — router
    # and escalation now use their own `escalation_model_chain` /
    # `router_model_chain` below, so they're NOT in this list):
    #   LIGHT    — MEMORY (rolling chat-history summarization) only. A cheap
    #              compression task, so it leads with the cheapest capable
    #              model (Gemini Flash Lite); no weak 8B models, keyless Ollama
    #              + free-vision tail like the others.
    #   STANDARD — CHAT, HINT, JUDGE. The workhorse quality tier: solid general
    #              reasoning, floor of Flash / Haiku / 70B / DeepSeek.
    #   HEAVY    — SOLUTION (worked solutions) only. Leads GPT-4o, then
    #              *strong-but-cheap math* models (DeepSeek-V3, gpt-oss-120b)
    #              deliberately AHEAD of the pricier flagships (Sonnet, Gemini
    #              Pro): DeepSeek-V3 is an excellent math reasoner at ~1/15th
    #              Sonnet's price, so for a math tutor that ordering is correct,
    #              not a cost bug — the flagships remain as later fallbacks.
    # No genuinely weak model (the old Llama-3.1-8B entries) appears in any
    # chain now. Within a tier the ordering rules are unchanged: cloud-first;
    # providers interleaved so a single provider's outage/rate-limit falls
    # through to a different one (an OpenRouter 402 shouldn't skip straight to
    # another OpenRouter entry); Ollama Cloud kept ahead of Alibaba/GitHub
    # (it's the only provider CI's eval job has a key for, so all-keys
    # environments should load it before Alibaba/GitHub's tighter limits); and
    # the free Gemma vision model closes every chain as the last-resort
    # image-capable fallback (the Ollama Cloud gpt-oss models are text-only).
    # Configurable via env, e.g. TIER_MODEL_CHAINS='{"heavy": ["openrouter:openai/gpt-4o"]}'.
    tier_model_chains: dict[ModelTier, list[str]] = Field(
        default_factory=lambda: {
            ModelTier.LIGHT: [
                Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE),
                Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
                Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
                Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_LLAMA_3_3_70B),
                Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_20B_CLOUD),
                Provider.ALIBABA.model_id(Model.QWEN_TURBO),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            ],
            ModelTier.STANDARD: [
                Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
                Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
                Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_HAIKU_4_5),
                # gpt-oss-120b (not 20b) for the keyless Ollama-Cloud slot: it
                # respects STANDARD's floor rather than dropping to a 20B
                # model, and is what CI's eval job (only OLLAMA_API_KEY) lands
                # STANDARD tasks on. LIGHT keeps 20b — appropriate for its tier.
                Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_120B_CLOUD),
                Provider.ALIBABA.model_id(Model.QWEN_PLUS),
                # Terminal vision-only safety net (Ollama gpt-oss is text-only)
                # — a free/keyless image-capable fallback, reached only if every
                # keyed vision provider above fails; not a STANDARD-quality
                # choice, just the last resort for an image-bearing call.
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            ],
            ModelTier.HEAVY: [
                Provider.OPENROUTER.model_id(Model.GPT_4O),
                Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
                Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
                Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_120B_CLOUD),
                Provider.ALIBABA.model_id(Model.QWEN_MAX),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            ],
        }
    )

    # Model chain for tool-group sub-agents (ai_tutor.tools.group_agent) —
    # their own tool-selection Reason->Act->Observe loop, isolated from the
    # orchestrator's chat model. Lives here rather than TutorSettings because
    # it's a flat fallback chain like default_model_chain/tier_model_chains
    # above, not a TaskType-keyed capability mapping. Tool selection over a
    # handful of mechanical tools needs far less strength than orchestration,
    # so this defaults to a cheaper OpenRouter model ahead of the
    # orchestrator's gpt-4o-mini as a fallback, then Groq/AnyAPI so a single
    # OpenRouter outage/circuit-trip doesn't take down every tool group —
    # same reasoning as tier_model_chains above. Ollama Cloud closes the
    # chain (tool-calling supported per MODEL_CAPABILITIES' defaults) so
    # group agents still work when only OLLAMA_API_KEY is configured — e.g.
    # CI's eval job (.github/workflows/ci.yml), which sets no other provider
    # key; without this every group agent 500s with "no tool-capable model
    # available" there. Configurable via env, e.g.
    # GROUP_TOOL_MODEL_CHAIN='["openrouter:google/gemini-2.5-flash-lite"]'.
    group_tool_model_chain: list[str] = Field(
        default_factory=lambda: [
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE),
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_1_8B),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_20B_CLOUD),
        ]
    )

    # Bespoke flat fallback chains for the two tutor tasks that need something
    # other than a shared tier chain — kept here beside default_model_chain /
    # tier_model_chains / group_tool_model_chain (all flat lists that name
    # concrete "<provider>:<model>" ids) rather than in TutorSettings, so no
    # feature-layer file references a Model/Provider name (see the architecture
    # rule "feature libraries must not know model names at all"). TutorSettings
    # maps the owning TaskType onto each of these; a TASK_MODEL_CHAINS env
    # override on that task still wins over these defaults.
    #
    # Escalation drops ANYAPI_GEMMA_4_26B_FREE, the one entry in the shared
    # HEAVY chain that's a genuinely weak free-tier model rather than a strong
    # model that's merely rate/credit-limited — every other HEAVY-tier task can
    # tolerate landing on it as a last resort, but an escalation answer that
    # "succeeds" on a weak model degrades silently (an incomplete/wrong
    # derivation that still returns 200, unlike every model ahead of it in the
    # chain, which at least fails loudly and falls through) — worse than the
    # same question failing over to the next stronger entry instead.
    # Configurable via env: ESCALATION_MODEL_CHAIN.
    escalation_model_chain: list[str] = Field(
        default_factory=lambda: [
            Provider.OPENROUTER.model_id(Model.GPT_4O),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
            Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
            Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
            Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_120B_CLOUD),
            Provider.ALIBABA.model_id(Model.QWEN_MAX),
            Provider.GITHUB.model_id(Model.GPT_4O),
        ]
    )

    # The Layer-1 tool router fires on every chat turn (high-frequency,
    # latency-sensitive) to do one trivial thing — pick a tool group and rate
    # confidence — so it leads with the cheapest fast capable classifier
    # (Gemini Flash Lite) instead of the LIGHT tier's gpt-4o-mini lead, drops
    # the vision/free tail (the router only ever sees the query text, never an
    # image), and keeps just a short, provider-diverse fallback with the keyless
    # Ollama-Cloud entry so routing still runs in CI's OLLAMA-only eval job.
    # Configurable via env: ROUTER_MODEL_CHAIN.
    router_model_chain: list[str] = Field(
        default_factory=lambda: [
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
            Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_20B_CLOUD),
        ]
    )

    # Model chain for ai_gateway.embeddings.embed_text — a single
    # Provider.OLLAMA_EMBED entry by default (still a list for consistency
    # with every other chain, and so a fallback could be added later without
    # a code change). Configurable via env, e.g.
    # EMBEDDING_MODEL_CHAIN='["ollama_embed:nomic-embed-text"]'.
    embedding_model_chain: list[str] = Field(
        default_factory=lambda: [Provider.OLLAMA_EMBED.model_id(Model.NOMIC_EMBED_TEXT)]
    )

    # Provider.OLLAMA_EMBED's connection — deliberately separate from
    # ollama_base_url/ollama_api_key (Provider.OLLAMA, used for chat), since
    # an Ollama Cloud API key can be authorized for /api/chat but not
    # /api/embed (observed: 401 on embeddings, 200 on chat, same key).
    # Defaults to a local native Ollama server (`just ollama-up`, no auth
    # needed) rather than Ollama Cloud, so the escalation dedup's embedding
    # step doesn't depend on cloud embeddings access at all; override to
    # point at Ollama Cloud (with OLLAMA_EMBED_API_KEY) if that access is
    # ever confirmed working for a given account.
    ollama_embed_base_url: str = Field(
        default="http://localhost:11434", validation_alias="OLLAMA_EMBED_API_URL"
    )
    ollama_embed_api_key: str = Field(default="", validation_alias="OLLAMA_EMBED_API_KEY")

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

    # logs/app.log rotation: rotate once it hits log_max_bytes, keep up to
    # log_backup_count rotated files (app.log.1, .2, ...) before deleting the
    # oldest, so disk usage stays bounded without external logrotate setup.
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 5

    @model_validator(mode="after")
    def _default_to_standard(self) -> "Settings":
        # An unset default_model_chain aliases to the STANDARD tier rather than
        # carrying a duplicate list — so the uncategorized-task fallback tracks
        # the workhorse tier's floor automatically instead of drifting from it.
        if not self.default_model_chain:
            self.default_model_chain = self.tier_model_chains[ModelTier.STANDARD]
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
