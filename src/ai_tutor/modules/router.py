"""Layer-1 intent-classification module for the 2-layer tool router.

Given a user request and a taxonomy of the tool groups a task is allowed to
use, it returns the single group the request most likely needs — or `None`
when no group clearly applies. This is the cheap, deterministic
"which domain?" step that lets Layer 2 (`ai_tutor.tools.router` +
`storages` catalog) restrict its embedding search to one group's tools
instead of the whole registry, keeping the master LLM's context to a handful
of relevant tool schemas. A normal `BaseModule`, so it gets gateway
fallback/circuit-breaking like every other LLM call; routed through
`TaskType.ROUTER` (LIGHT tier) by its caller.

Reasoning-before-verdict (same idiom as `JudgeModule`) so the group choice is
conditioned on a brief rationale rather than guessed; `group_id` is a bare
string (not an enum) because the *allowed* set varies per call — the caller
validates the returned id against the groups it offered and treats anything
unrecognized, or `None`, as "no group / fall back"."""

from pydantic import BaseModel, Field

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_ROUTER_PROMPT = """\
You are a fast intent router for a tutoring system's tools. You are given a
student's message and a list of tool GROUPS, each with an id and a short
description of the domain it covers. Pick the SINGLE group whose tools are
most likely needed to answer the message, return its id, and rate your
confidence.

Choose a group whenever the message plausibly involves that domain's kind of
work (a calculation, conversion, lookup, etc.). Return null when the message
is purely conceptual/discussion with no chance of needing any listed group's
tools.

`confidence` (0-1) is how sure you are that the chosen group's routine tools
can ACTUALLY handle the request on their own. Give HIGH confidence for a
direct, in-domain task (evaluate an expression, convert units, compute a
mean). Give LOW confidence when the problem is hard, unusual, or multi-step
in a way a single group's basic tools won't cleanly cover — a proof, a
closed-form derivation, a combinatorial recurrence, or a question spanning
several domains — even if one group looks superficially closest. A low score
makes the system fall back to a broader tool set (including an escalation
path built for exactly those hard cases), so err low when unsure rather than
forcing a routine tool onto a problem it can't solve.

Reason briefly first, then give the id (or null) and the confidence."""


class ToolGroupChoice(BaseModel):
    """One selectable group in the router's taxonomy."""

    group_id: str
    description: str


class RouterInput(BaseModel):
    query: str
    groups: list[ToolGroupChoice]


class RouterOutput(BaseModel):
    # Reasoning first so the id is conditioned on it, not the other way round.
    reasoning: str
    group_id: str | None = Field(
        default=None, description="The chosen group's id, or null if none clearly applies."
    )
    # Defaults to fully-confident so a model/schema that omits it (or a test
    # constructing the output by hand) behaves as a normal confident route;
    # the router only *falls back* on an explicit low score.
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="0-1 confidence that the chosen group's routine tools can handle the "
        "request; low for hard/unusual/multi-domain problems.",
    )


class RouterModule(BaseModule[RouterInput, RouterOutput]):
    output_schema = RouterOutput

    def render_input(self, data: RouterInput) -> str:
        lines = [f"- {choice.group_id}: {choice.description}" for choice in data.groups]
        taxonomy = "\n".join(lines)
        return f"Tool groups:\n{taxonomy}\n\nStudent message:\n{data.query}"


def default_router_config(model_chain: list[str] | None) -> ModuleConfig:
    return ModuleConfig(
        model_chain=model_chain, system_prompt=DEFAULT_ROUTER_PROMPT, temperature=0.0
    )
