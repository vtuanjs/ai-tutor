"""ai_tutor-specific settings: how each capability maps to a model tier.

The gateway (`ai_gateway.settings.Settings`) only knows about generic model
tiers and their fallback chains — it has no notion of "chat", "hint", or
"solution". Mapping those tutor capabilities onto tiers is tutor policy, so
it lives here instead.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.model_tier import ModelTier
from ai_gateway.models import Model
from ai_gateway.providers import Provider
from ai_gateway.settings import get_settings as get_gateway_settings
from ai_gateway.weight_resolver import escalate_for_input_size
from ai_tutor.task_type import TaskType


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
            TaskType.HINT: ModelTier.LIGHT,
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
        }
    )

    # Per-task model chain overrides, take precedence over the tier
    # resolution above for a task that needs something bespoke. Configurable
    # via env, e.g. TASK_MODEL_CHAINS='{"hint": ["ollama:qwen3:4b"]}'.
    task_model_chains: dict[TaskType, list[str]] = Field(default_factory=dict)

    # Which tools (by registry name, see ai_tutor.tools.TOOL_REGISTRY) each
    # task may call; tasks not listed get none. Configurable via env, e.g.
    # TASK_TOOLS='{"chat": ["calculate"]}'.
    #
    # Chat is granted the *group* tools (one per domain package under
    # ai_tutor.tools, e.g. ai_tutor.tools.math), not the ~50 raw
    # per-capability tools they wrap — each group tool delegates to its own
    # sub-agent with an isolated tool loop (ai_tutor.tools.group_agent), so
    # the chat call's prompt carries one small schema per domain instead of
    # every underlying tool's schema and tool-call transcript.
    task_tools: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: [
                "math_tools_agent",
                "text_tools_agent",
                "measurement_tools_agent",
                "quant_tools_agent",
                "datetime_tools_agent",
                "physics_tools_agent",
            ],
        }
    )

    # Which guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run
    # on each task's input; tasks not listed get none. Configurable via
    # env, e.g.
    # TASK_GUARDRAILS='{"chat": ["pii_redactor"]}'.
    task_guardrails: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: ["pii_redactor", "prompt_injection_filter"],
        }
    )

    # Input size (characters) at/above which a task's weight escalates one
    # tier (e.g. a LIGHT hint request with a huge question body runs on
    # STANDARD instead). Configurable via env: WEIGHT_ESCALATION_CHAR_THRESHOLD.
    weight_escalation_char_threshold: int = 4000

    # Model chain for tool-group sub-agents (ai_tutor.tools.group_agent) —
    # their own tool-selection Reason->Act->Observe loop, isolated from the
    # orchestrator's chat model. Tool selection over a handful of mechanical
    # tools needs far less strength than orchestration, so this defaults to a
    # cheaper OpenRouter model (still via the "openai" provider, see
    # Settings.openai_base_url) ahead of the orchestrator's gpt-4o-mini as a
    # fallback. Configurable via env, e.g.
    # GROUP_TOOL_MODEL_CHAIN='["openai:google/gemini-2.5-flash-lite"]'.
    group_tool_model_chain: list[str] = Field(
        default_factory=lambda: [
            Provider.OPENAI.model_id(Model.GEMINI_2_5_FLASH_LITE),
            Provider.OPENAI.model_id(Model.GPT_4O_MINI),
        ]
    )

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
