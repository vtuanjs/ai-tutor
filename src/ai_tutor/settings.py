"""ai_tutor-specific settings: how each capability maps to a model tier.

The gateway (`ai_gateway.settings.Settings`) only knows about generic model
tiers and their fallback chains — it has no notion of "chat", "hint", or
"solution". Mapping those tutor capabilities onto tiers is tutor policy, so
it lives here instead.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.guardrails import GuardrailName
from ai_gateway.model_tier import ModelTier
from ai_gateway.models import Model
from ai_gateway.providers import Provider
from ai_gateway.settings import get_settings as get_gateway_settings
from ai_gateway.weight_resolver import escalate_for_input_size
from ai_tutor.task_type import TaskType
from ai_tutor.tool_names import GroupToolName


class TutorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # How much model strength each task needs. Drives which tier chain (and
    # therefore fallback order) a task resolves to. Configurable via env,
    # e.g. TASK_WEIGHTS='{"hint": "light"}'.
    task_weights: dict[TaskType, ModelTier] = Field(
        default_factory=lambda: {
            # Hints look easy but are pedagogically subtle (progressive,
            # answer-not-revealed) — a weak LIGHT model tends to leak the
            # answer or misorder the hints, so hint generation runs on the
            # STANDARD tier.
            TaskType.HINT: ModelTier.STANDARD,
            TaskType.CHAT: ModelTier.STANDARD,
            TaskType.SOLUTION: ModelTier.HEAVY,
            # Judging demands more than generating: default STANDARD. To
            # avoid self-preference bias, point this at a different model
            # family than the task under evaluation, e.g.
            # TASK_MODEL_CHAINS='{"judge": ["anthropic:claude-sonnet-5"]}'.
            TaskType.JUDGE: ModelTier.STANDARD,
            # Summarizing already-generated conversation is a compression
            # task, not a generation one: LIGHT is plenty.
            TaskType.MEMORY: ModelTier.LIGHT,
            # A computational question none of the domain tool groups could
            # answer needs the strongest model available, same tier as
            # worked solutions. To get genuine extended-thinking mode (see
            # ai_gateway.thinking.thinking_kwargs) rather than just a
            # stronger plain model, point this at a direct
            # "anthropic:"/"google_genai:" model id via TASK_MODEL_CHAINS —
            # the default HEAVY chain's AnyAPI-routed entries don't qualify,
            # since thinking_kwargs dispatches on the literal provider
            # prefix, not the underlying model brand.
            TaskType.ESCALATION: ModelTier.HEAVY,
            # Layer-1 intent routing is a fast, high-throughput
            # classification task (pick one group id), not a generation one —
            # LIGHT is plenty, matching the spec's "fast, cost-efficient"
            # router model.
            TaskType.ROUTER: ModelTier.LIGHT,
        }
    )

    # Per-task model chain overrides, take precedence over the tier
    # resolution above for a task that needs something bespoke. Configurable
    # via env, e.g. TASK_MODEL_CHAINS='{"hint": ["ollama:qwen3:4b"]}'.
    #
    # ESCALATION gets its own override rather than riding the shared HEAVY
    # chain (`Settings.tier_model_chains`) verbatim: it drops
    # `ANYAPI_GEMMA_4_26B_FREE`, the one entry there that's a genuinely weak
    # free-tier model rather than a strong model that's merely
    # rate/credit-limited — every other HEAVY-tier task can tolerate landing
    # on it as a last resort, but an escalation answer that "succeeds" on a
    # weak model degrades silently (an incomplete/wrong derivation that
    # still returns 200, unlike every model ahead of it in the chain, which
    # at least fails loudly and falls through) — worse than the same
    # question failing over to the next stronger entry instead.
    task_model_chains: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.ESCALATION: [
                Provider.OPENROUTER.model_id(Model.GPT_4O),
                Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
                Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
                Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
                Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
                Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_120B_CLOUD),
                Provider.ALIBABA.model_id(Model.QWEN_MAX),
                Provider.GITHUB.model_id(Model.GPT_4O),
            ]
        }
    )

    # Which tools (by registry name, see ai_tutor.tools.TOOL_REGISTRY) each
    # task may call; tasks not listed get none. Configurable via env, e.g.
    # TASK_TOOLS='{"chat": ["calculate"]}'.
    #
    # Every listed task is granted the *group* tools (one per domain package
    # under ai_tutor.tools, e.g. ai_tutor.tools.math), not the ~60 raw
    # per-capability tools they wrap — each group tool delegates to its own
    # sub-agent with an isolated tool loop (ai_tutor.tools.group_agent), so
    # the call's prompt carries one small schema per domain instead of every
    # underlying tool's schema and tool-call transcript. Hint and solution
    # get the same domain groups as chat (minus escalation, which exists to
    # rescue an ongoing conversational exchange — a hint/solution miss just
    # falls back to the model's own reasoning for that one field instead).
    task_tools: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: [
                GroupToolName.MATH,
                GroupToolName.TEXT,
                GroupToolName.MEASUREMENT,
                GroupToolName.QUANT,
                GroupToolName.DATETIME,
                GroupToolName.PHYSICS,
                GroupToolName.CHEMISTRY,
                GroupToolName.ESCALATION,
            ],
            TaskType.HINT: [
                GroupToolName.MATH,
                GroupToolName.TEXT,
                GroupToolName.MEASUREMENT,
                GroupToolName.QUANT,
                GroupToolName.DATETIME,
                GroupToolName.PHYSICS,
                GroupToolName.CHEMISTRY,
            ],
            TaskType.SOLUTION: [
                GroupToolName.MATH,
                GroupToolName.TEXT,
                GroupToolName.MEASUREMENT,
                GroupToolName.QUANT,
                GroupToolName.DATETIME,
                GroupToolName.PHYSICS,
                GroupToolName.CHEMISTRY,
            ],
        }
    )

    # Which guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run
    # on each task's input; tasks not listed get none. Configurable via
    # env, e.g.
    # TASK_GUARDRAILS='{"chat": ["pii_redactor"]}'.
    task_guardrails: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
            TaskType.HINT: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
            TaskType.SOLUTION: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
        }
    )

    # Input size (characters) at/above which a task's weight escalates one
    # tier (e.g. a LIGHT hint request with a huge question body runs on
    # STANDARD instead). Configurable via env: WEIGHT_ESCALATION_CHAR_THRESHOLD.
    weight_escalation_char_threshold: int = 4000

    # Hard budget on the main chat loop's Reason -> Act -> Observe rounds
    # (ai_tutor.agents.ai_tutor.flows.tutor_flow.TutorFlow.chat_reply); past
    # it, the model must answer from what it already has. Prevents runaway
    # tool loops. Configurable via env: MAX_TOOL_ROUNDS.
    max_tool_rounds: int = 3

    # Same budget, but for a tool group's own isolated sub-agent loop
    # (ai_tutor.tools.group_agent.ToolGroupAgent) — independent of, and
    # typically smaller than or equal to, max_tool_rounds above. Configurable
    # via env: MAX_GROUP_TOOL_ROUNDS.
    max_group_tool_rounds: int = 3

    # Minimum cosine similarity (ai_tutor.tools.escalation.agent, via
    # pkg.utils.cosine_similarity) between a new question's embedding and a
    # previously-escalated one, for the escalation tool group to reuse that
    # prior answer instead of paying for another stronger-model call.
    # Configurable via env: ESCALATION_SIMILARITY_THRESHOLD.
    escalation_similarity_threshold: float = 0.92

    # 2-layer tool routing (ai_tutor.tools.router.ToolRouter): when a task is
    # granted *group* tools, a fast Layer-1 router picks one group and a
    # Layer-2 embedding-ranked SQL query over the `ai_tools` catalog
    # (populated by `just sync-tools`) narrows it to the top
    # `tool_retrieval_limit` raw tools bound directly to the model — instead
    # of binding every group's sub-agent tool. On any uncertainty (routing
    # disabled, no group chosen, empty/unsynced catalog, DB error) it degrades
    # to binding the task's configured tools as-is, so an un-synced deployment
    # keeps working (it just pays one router call and falls back). Disable to
    # restore the pre-routing group-tool behavior unconditionally.
    # Configurable via env: TOOL_ROUTING_ENABLED / TOOL_RETRIEVAL_LIMIT.
    tool_routing_enabled: bool = True
    tool_retrieval_limit: int = 5

    # Minimum Layer-1 router self-confidence (RouterOutput.confidence, 0-1)
    # for the routed group's narrowed tools to be used. Below it, the router
    # treats the classification as low-confidence and falls back to binding
    # the task's full configured group-tool set (which includes the
    # escalation catch-all) — so a hard/unusual/multi-domain question the
    # router only superficially fit into one domain isn't forced onto that
    # domain's routine tools. Configurable via env: ROUTER_CONFIDENCE_THRESHOLD.
    router_confidence_threshold: float = 0.6

    # Once a chat thread's message count passes this, older messages are
    # folded into a rolling summary instead of kept verbatim (see
    # ai_tutor.agents.ai_tutor.memory.condense_history). Configurable via
    # env: KEEP_RECENT_TURNS.
    keep_recent_turns: int = 10

    # Plain psycopg DSN for the LangGraph checkpoint tables
    # (langgraph-checkpoint-postgres uses psycopg directly, not SQLAlchemy) —
    # separate from storages' DATABASE_URL (an SQLAlchemy "+asyncpg" DSN for
    # the ORM-backed User/ChatThreadOwner tables) even though both point at
    # the same Postgres instance by default. Defaults to the docker-compose
    # Postgres from `just up`. Configurable via env: CHECKPOINT_DATABASE_URL.
    checkpoint_database_url: str = "postgresql://ai_tutor:ai_tutor@localhost:5433/ai_tutor"

    # Origins allowed to call this API cross-origin with credentials (the
    # refresh-token cookie, the Authorization header) — the web UI is always
    # a separate origin from this backend, e.g. local/docker-compose.yml's
    # "app" profile (web on :8000, backend on :3000; see web/src/lib/config.js)
    # and dev mode (`just web-dev` on :8000, `just dev` on :3000). Configurable
    # via env, e.g. CORS_ALLOWED_ORIGINS='["https://tutor.example.com"]'.
    cors_allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8000"])

    def model_chain_for(self, task: TaskType, input_chars: int = 0) -> list[str] | None:
        if task in self.task_model_chains:
            return self.task_model_chains[task]
        tier = self.task_weights.get(task)
        if tier is None:
            return None
        tier = escalate_for_input_size(tier, input_chars, self.weight_escalation_char_threshold)
        return get_gateway_settings().tier_model_chains.get(tier)

    def tools_for(self, task: TaskType) -> list[str]:
        return self.task_tools.get(task, [])

    def guardrails_for(self, task: TaskType) -> list[str]:
        return self.task_guardrails.get(task, [])


@lru_cache
def get_settings() -> TutorSettings:
    return TutorSettings()
