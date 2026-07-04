"""Rolling-summary module: compresses older chat turns into a running
summary (ai.md §3/§6: context window management, short-term memory
summarization) so long tutoring threads stop growing the prompt linearly.
Called from `ai_tutor.agents.ai_tutor.memory.condense_history`.
"""

from pydantic import BaseModel

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_SUMMARY_PROMPT = """\
You maintain a running summary of an ongoing tutoring conversation. You are
given the previous summary (if any) and the next chunk of the transcript.
Produce an updated summary that preserves: the topic/problem being worked
on, key facts and numbers already established (e.g. tool results), what the
student has tried, and any hints already given. Be concise — this replaces
the raw transcript, not a copy of it. Never invent details that aren't in
the input."""


class SummaryInput(BaseModel):
    existing_summary: str | None = None
    transcript: str


class SummaryOutput(BaseModel):
    summary: str


class SummaryModule(BaseModule[SummaryInput, SummaryOutput]):
    output_schema = SummaryOutput

    def render_input(self, data: SummaryInput) -> str:
        parts = []
        if data.existing_summary:
            parts.append(f"Previous summary:\n{data.existing_summary}")
        parts.append(f"Next chunk of transcript to fold in:\n{data.transcript}")
        return "\n\n".join(parts)


def default_summary_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_SUMMARY_PROMPT, temperature=0.0)
